from dataclasses import dataclass
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models.attention import FeedForward
from diffusers.models.embeddings import (
    GaussianFourierProjection,
    TimestepEmbedding,
    get_2d_sincos_pos_embed,
    get_timestep_embedding,
)
from einops import rearrange, repeat
from torch import Tensor, nn
from torch.nn import functional
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from torch.utils.checkpoint import checkpoint
from SpeakUp.models.schema import WorldModelConfig


@dataclass(frozen=True)
class AttentionContext:
    """Projected keys and values for attention over a fixed observation."""

    keys: Tensor
    values: Tensor


@dataclass(frozen=True)
class RolloutConditioning:
    """Attention mask and per-block projections shared by all solver steps for one opening."""

    mask: Tensor | BlockMask
    backbone: tuple[AttentionContext, ...]
    head: tuple[AttentionContext, ...]


def zero_linear(inputs: int, outputs: int) -> nn.Linear:
    """
    Create a projection that contributes zero to the residual path at initialization.

    @param: inputs - Input feature width. (int)
    @param: outputs - Output feature width. (int)

    Returns:
        nn.Linear - Linear projection initialized to zero.
    """
    layer = nn.Linear(inputs, outputs)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Attention(nn.Module):
    """Attend jointly to image patches and audio tokens while keeping separate projections for each."""

    def __init__(self, dimension: int, heads: int, patches: int, backend: str) -> None:
        """
        Set up separate projections for each modality.

        @param: dimension - Token width. (int)
        @param: heads - Number of attention heads. (int)
        @param: patches - Image tokens per frame before the audio tokens. (int)
        @param: backend - Attention implementation to use. (str)

        Returns:
            None
        """
        super().__init__()
        head_dimension = dimension // heads
        self.heads, self.patches, self.backend = heads, patches, backend
        self.flex_attention = torch.compile(flex_attention, dynamic=False)
        self.query_projection = nn.Linear(dimension, dimension)
        self.key_projection = nn.Linear(dimension, dimension)
        self.value_projection = nn.Linear(dimension, dimension)
        self.output_projection = nn.Linear(dimension, dimension)
        self.query_norm = nn.RMSNorm(head_dimension)
        self.key_norm = nn.RMSNorm(head_dimension)
        self.audio_projections = nn.ModuleDict(
            {name: nn.Linear(dimension, dimension) for name in ("query", "key", "value", "output")}
        )
        self.audio_projections.update({name: nn.RMSNorm(head_dimension) for name in ("query_norm", "key_norm")})

    def project(self, grid: Tensor, name: str) -> Tensor:
        """
        Project tokens and normalize queries and keys per head.

        @param: grid - Frame tokens with patches preceding sound channels. (Tensor)
        @param: name - Projection to apply, such as query or key. (str)

        Returns:
            Tensor - Projected tokens with the original batch and frame axes.
        """
        video_projection, video_norm = {
            "query": (self.query_projection, self.query_norm),
            "key": (self.key_projection, self.key_norm),
            "value": (self.value_projection, None),
            "output": (self.output_projection, None),
        }[name]
        patches = self.patches
        projected = torch.cat(
            (video_projection(grid[:, :, :patches]), self.audio_projections[name](grid[:, :, patches:])), dim=2
        )
        if video_norm is None:
            return projected
        split = rearrange(projected, "... (head channel) -> ... head channel", head=self.heads)
        normalized = torch.cat(
            (video_norm(split[:, :, :patches]), self.audio_projections[f"{name}_norm"](split[:, :, patches:])), dim=2
        )
        return rearrange(normalized, "... head channel -> ... (head channel)")

    def prepare_context(self, context: Tensor) -> AttentionContext:
        """
        Cache the context keys and values.

        @param: context - Embedded observation tokens. (Tensor)

        Returns:
            AttentionContext - Keys and values reusable across attention calls.
        """
        return AttentionContext(self.project(context, "key"), self.project(context, "value"))

    def forward(self, query: Tensor, context: Tensor | AttentionContext, mask: Tensor | BlockMask | None) -> Tensor:
        """
        Flatten frames and tokens for attention, then restore the original query grid.

        @param: query - Tokens to update. (Tensor)
        @param: context - Tokens to attend to or their cached projections. (Tensor | AttentionContext)
        @param: mask - Allowed query and key pairs, or None for unrestricted attention. (Tensor |
            BlockMask | None)

        Returns:
            Tensor - Updated tokens with the query grid's shape.
        """
        if isinstance(context, Tensor):
            context = self.prepare_context(context)
        queries, keys, values = (
            rearrange(tokens, "batch time token (head channel) -> batch head (time token) channel", head=self.heads)
            for tokens in (self.project(query, "query"), context.keys, context.values)
        )
        if not isinstance(mask, BlockMask):
            attended = functional.scaled_dot_product_attention(queries, keys, values, attn_mask=mask)
        else:
            attended = self.flex_attention(
                queries.to(values.dtype),
                keys.to(values.dtype),
                values,
                block_mask=mask,
                kernel_options={"BACKEND": "FLASH" if self.backend == "flex_flash" else "TRITON"},
            )
        grid = rearrange(
            attended, "batch head (time token) channel -> batch time token (head channel)", token=query.shape[2]
        )
        return self.project(grid, "output")


class Block(nn.Module):
    """Update the noisy forecast using self-attention, attention to the opening and a feed-forward layer."""

    def __init__(self, dimension: int, heads: int, mlp_ratio: float, patches: int, backend: str) -> None:
        """
        Start with the residual gates closed.

        @param: dimension - Hidden width. (int)
        @param: heads - Number of attention heads. (int)
        @param: mlp_ratio - Feed-forward expansion factor. (float)
        @param: patches - Video tokens per frame. (int)
        @param: backend - Attention implementation to use. (str)

        Returns:
            None
        """
        super().__init__()
        self.patches = patches
        inner_dim = int(2 * dimension * mlp_ratio / 3)
        self.self_attention = Attention(dimension, heads, patches, backend)
        self.cross_attention = Attention(dimension, heads, patches, backend)
        self.feed_forward = FeedForward(dimension, inner_dim=inner_dim, activation_fn="swiglu")
        self.norm = nn.RMSNorm(dimension, elementwise_affine=False)
        self.context_norm = nn.RMSNorm(dimension)
        self.modulation = nn.Sequential(nn.SiLU(), zero_linear(dimension, 9 * dimension))
        self.audio_layers = nn.ModuleDict(
            {
                "feed_forward": FeedForward(dimension, inner_dim=inner_dim, activation_fn="swiglu"),
                "context_norm": nn.RMSNorm(dimension),
                "modulation": nn.Sequential(nn.SiLU(), zero_linear(dimension, 9 * dimension)),
            }
        )

    def apply_modalities(self, grid: Tensor, video: nn.Module, name: str) -> Tensor:
        """
        Run the video and audio layers separately.

        @param: grid - Joint video and audio tokens. (Tensor)
        @param: video - Module applied to the leading patch tokens. (nn.Module)
        @param: name - Matching audio layer name. (str)

        Returns:
            Tensor - Transformed video and audio tokens in their original order.
        """
        patches = self.patches
        return torch.cat((video(grid[:, :, :patches]), self.audio_layers[name](grid[:, :, patches:])), dim=2)

    def prepare_context(self, context: Tensor) -> AttentionContext:
        """
        Normalize and project the context for this block.

        @param: context - Embedded observations. (Tensor)

        Returns:
            AttentionContext - Normalized keys and values for cross-attention.
        """
        return self.cross_attention.prepare_context(self.apply_modalities(context, self.context_norm, "context_norm"))

    def forward(
        self, grid: Tensor, context: Tensor | AttentionContext, condition: Tensor, mask: Tensor | BlockMask
    ) -> Tensor:
        """
        Gate each residual update separately as the noise level changes.

        @param: grid - Forecast tokens. (Tensor)
        @param: context - Observed tokens or cached keys and values. (Tensor | AttentionContext)
        @param: condition - Noise-level embedding used to shift, scale and gate each update. (Tensor)
        @param: mask - Frame visibility mask for self-attention. (Tensor | BlockMask)

        Returns:
            Tensor - Token grid after all three residual updates.
        """
        condition = condition.expand(-1, -1, grid.shape[2], -1)
        modulation = self.apply_modalities(condition, self.modulation, "modulation")
        attention, cross, feed = modulation.chunk(3, dim=-1)
        self_shift, self_scale, self_gate = attention.chunk(3, dim=-1)
        cross_shift, cross_scale, cross_gate = cross.chunk(3, dim=-1)
        feed_shift, feed_scale, feed_gate = feed.chunk(3, dim=-1)
        attended = self.norm(grid) * (1 + self_scale) + self_shift
        grid = grid + self_gate * self.self_attention(attended, attended, mask)
        crossed = self.norm(grid) * (1 + cross_scale) + cross_shift
        if isinstance(context, Tensor):
            context = self.prepare_context(context)
        grid = grid + cross_gate * self.cross_attention(crossed, context, None)
        fed = self.norm(grid) * (1 + feed_scale) + feed_shift
        return grid + feed_gate * self.apply_modalities(fed, self.feed_forward, "feed_forward")


class Tokens(nn.Module):
    """Pack the image patches and audio channels for each frame into one sequence of tokens."""

    def __init__(
        self, video_dimension: int, audio_dimension: int, hidden: int, grid: tuple[int, int], channels: int
    ) -> None:
        """
        Precompute patch and channel positions.

        @param: video_dimension - Features per image patch. (int)
        @param: audio_dimension - Features per audio channel. (int)
        @param: hidden - Token embedding width. (int)
        @param: grid - Patch rows and columns. (tuple[int, int])
        @param: channels - Number of audio tokens per frame. (int)

        Returns:
            None
        """
        super().__init__()
        self.hidden, self.channels = hidden, channels
        self.video_projection = nn.Linear(video_dimension, hidden)
        self.audio_projection = nn.Linear(audio_dimension, hidden)
        self.modality_embedding = nn.Embedding(2, hidden)
        spatial = get_2d_sincos_pos_embed(hidden, grid, output_type="pt").float()
        channel = get_timestep_embedding(torch.arange(channels).float(), hidden, flip_sin_to_cos=True)
        self.register_buffer("spatial_positions", spatial, persistent=False)
        self.register_buffer("channel_positions", channel - channel.mean(dim=0, keepdim=True), persistent=False)

    def forward(self, video: Tensor, audio: Tensor, start: int, action: Tensor | float = 0.0) -> Tensor:
        """
        Place audio tokens after the image patches in each frame.

        All tokens in a frame share its time and action embeddings. Patch positions and channel embeddings
        distinguish tokens within that frame.

        @param: video - Patch vectors per frame. (Tensor)
        @param: audio - Concatenated channel features per frame. (Tensor)
        @param: start - Position of the first frame relative to the forecast. (int)
        @param: action - Action embedding broadcast across tokens. (Tensor | float)

        Returns:
            Tensor - Joint frame tokens with positional and modality embeddings.
        """
        times = torch.arange(start, start + video.shape[1], device=video.device, dtype=torch.float32)
        frames = get_timestep_embedding(times, self.hidden, flip_sin_to_cos=True)
        audio = rearrange(audio, "batch time (channel feature) -> batch time channel feature", channel=self.channels)
        video_tokens = (
            self.video_projection(video) + self.modality_embedding.weight[0] + self.spatial_positions.to(video)
        )
        audio_tokens = self.audio_projection(audio) + self.modality_embedding.weight[1] + self.channel_positions
        return torch.cat((video_tokens, audio_tokens), dim=2) + frames[None, :, None] + action


class OutputProjection(nn.Module):
    """Split the token grid back into video patches and packed audio features."""

    def __init__(self, hidden: int, outputs: int) -> None:
        """
        Zero the modulation and output weights.

        @param: hidden - Hidden token width. (int)
        @param: outputs - Features predicted per token. (int)

        Returns:
            None
        """
        super().__init__()
        self.normalization = nn.RMSNorm(hidden, elementwise_affine=False)
        self.modulation = nn.Sequential(nn.SiLU(), zero_linear(hidden, 2 * hidden))
        self.output_projection = zero_linear(hidden, outputs)

    def forward(self, tokens: Tensor, condition: Tensor) -> Tensor:
        """
        Scale and shift the tokens before projection.

        @param: tokens - Hidden tokens to decode. (Tensor)
        @param: condition - Embedding that supplies the scale and shift. (Tensor)

        Returns:
            Tensor - Predictions in the target feature space.
        """
        shift, scale = self.modulation(condition).chunk(2, dim=-1)
        return self.output_projection(self.normalization(tokens) * (1 + scale) + shift)


class FlowPredictor(nn.Module):
    """Estimate the video and audio velocities that move a noisy forecast toward its target.

    The backbone and prediction head attend to the same opening. During sampling the opening stays fixed,
    so each block can reuse its projected keys and values.
    """

    def __init__(self, video_dimension: int, audio_dimension: int, channels: int, config: WorldModelConfig) -> None:
        """
        Build the backbone, head and optional control adapter.

        @param: video_dimension - Features per patch. (int)
        @param: audio_dimension - Audio feature width per channel. (int)
        @param: channels - Audio channels represented in each frame. (int)
        @param: config - Backbone, head and action settings. (WorldModelConfig)

        Returns:
            None
        """
        super().__init__()
        hidden, grid = config.backbone.hidden_dimension, config.spatial_grid
        patches = grid[0] * grid[1]
        self.activation_checkpointing = False
        backend = config.attention_backend
        if backend == "auto":
            major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else None
            backend = {8: "flex", 9: "flex_flash", 10: "flex", 12: "flex"}.get(major, "sdpa")
        self.backend = backend
        self.noise_time_projection = GaussianFourierProjection(hidden // 2, scale=1.0, set_W_to_weight=False, log=False)
        self.null_action = nn.Parameter(torch.zeros(config.action_dimension))
        self.control_settings = config.recorded_controls
        if self.control_settings is not None:
            scales = self.control_settings.axis_scales
            self.register_buffer("axis_scales", torch.tensor(scales), persistent=False)
            self.control_adapter = zero_linear(self.control_settings.buttons + len(scales), config.action_dimension)
        self.backbone_target_tokens = Tokens(video_dimension, audio_dimension, hidden, grid, channels)
        self.backbone_context_tokens = Tokens(video_dimension, audio_dimension, hidden, grid, channels)
        self.backbone_action_projection = nn.Linear(config.action_dimension, hidden, bias=False)
        self.start_time_embedding, self.duration_embedding, self.context_noise_embedding = (
            TimestepEmbedding(hidden, hidden * 4, out_dim=hidden) for embedding in range(3)
        )
        self.backbone_blocks = nn.ModuleList(
            Block(hidden, config.backbone.heads, config.mlp_ratio, patches, backend)
            for layer in range(config.backbone.layers)
        )
        head = config.diffusion_head.hidden_dimension
        self.diffusion_head = nn.ModuleDict(
            {
                "target_tokens": Tokens(video_dimension, audio_dimension, head, grid, channels),
                "context_tokens": Tokens(video_dimension, audio_dimension, head, grid, channels),
                "action_projection": nn.Linear(config.action_dimension, head, bias=False),
                "condition_projection": nn.Linear(hidden, head),
                "blocks": nn.ModuleList(
                    Block(head, config.diffusion_head.heads, config.mlp_ratio, patches, backend)
                    for layer in range(config.diffusion_head.layers)
                ),
                "video_output": OutputProjection(head, video_dimension),
                "audio_output": OutputProjection(head, audio_dimension),
            }
        )

    def attention_projections(self) -> dict[str, nn.Linear]:
        """
        Look up attention projections by name.

        Returns:
            dict[str, nn.Linear] - Named linear layers available for attention adaptation.
        """
        return {
            name: layer
            for name, layer in self.named_modules(prefix="predictor")
            if isinstance(layer, nn.Linear)
            and name.endswith(
                (".query_projection", ".value_projection", ".audio_projections.query", ".audio_projections.value")
            )
        }

    def embed_controls(self, controls: Tensor | None) -> Tensor:
        """
        Embed one action per frame and broadcast it across the frame's tokens.

        Missing controls and frames marked invalid use the learned default action. Valid frames add a
        correction from the buttons and scaled axes, even when the recorded movement is zero.

        @param: controls - Packed buttons and axes with an optional validity bit, or None for unknown
            actions. (Tensor | None)

        Returns:
            Tensor - Per-frame embeddings with a singleton token axis, or the shared default vector.
        """
        if controls is None:
            return self.null_action
        assert self.control_settings is not None, "Configure recorded controls to condition on actions"
        if self.control_settings.validity_flag:
            valid, controls = controls[..., :1], controls[..., 1:]
        else:
            valid = 1.0
        buttons = controls[..., : self.control_settings.buttons]
        # Preserve the sign and small movements while compressing large controller spikes.
        axes = torch.asinh(controls[..., self.control_settings.buttons :] / self.axis_scales)
        action = self.control_adapter(torch.cat((buttons, axes), dim=-1)) * valid + self.null_action
        return rearrange(action, "batch time feature -> batch time 1 feature")

    def frame_mask(self, video: Tensor, audio: Tensor) -> Tensor | BlockMask:
        """
        Allow all tokens in the current and earlier frames.

        All patches and audio tokens from one frame can see each other. Apply causality to frame indices
        so the order of tokens inside a frame makes no difference.

        @param: video - Video tensor defining frame and patch counts. (Tensor)
        @param: audio - Packed features defining audio tokens per frame. (Tensor)

        Returns:
            Tensor | BlockMask - Dense or block mask permitting attention through the current frame.
        """
        steps, patches = video.shape[1:3]
        tokens = patches + audio.shape[-1] // self.backbone_target_tokens.audio_projection.in_features
        if self.backend == "sdpa":
            # Flattening interleaves modalities. A token-level triangle would hide peers in the same frame.
            frames = repeat(torch.arange(steps, device=video.device), "time -> (time token)", token=tokens)
            return frames[:, None] >= frames[None, :]

        block_size = 128
        length = steps * tokens
        starts = torch.arange(0, length, block_size, device=video.device)
        ends = starts + block_size - 1
        first_frame = starts // tokens
        last_frame = ends.clamp_max(length - 1) // tokens
        complete_blocks = ends < length
        nonempty = last_frame[:, None] >= first_frame[None, :]
        # Skip elementwise masking only when the earliest query can see even the latest key in both full blocks.
        full = (first_frame[:, None] >= last_frame[None, :]) & complete_blocks[:, None] & complete_blocks[None, :]
        partial = nonempty & ~full

        return BlockMask.from_kv_blocks(
            partial.sum(dim=-1, dtype=torch.int32)[None, None],
            partial.int().argsort(dim=-1, descending=True, stable=True).int()[None, None],
            full.sum(dim=-1, dtype=torch.int32)[None, None],
            full.int().argsort(dim=-1, descending=True, stable=True).int()[None, None],
            BLOCK_SIZE=block_size,
            mask_mod=lambda batch, head, query, key: query // tokens >= key // tokens,
            seq_lengths=(length, length),
        )

    def context_tokens(self, video: Tensor, audio: Tensor, controls: Tensor | None) -> tuple[Tensor, Tensor]:
        """
        Number the observed frames backwards from -1 so the first forecast frame starts at zero.

        @param: video - Observed patches. (Tensor)
        @param: audio - Observed audio channels. (Tensor)
        @param: controls - Optional controls recorded during the opening. (Tensor | None)

        Returns:
            tuple[Tensor, Tensor] - Opening tokens for the backbone and diffusion head, respectively.
        """
        start = -video.shape[1]
        action = self.embed_controls(controls)
        head_action = 0.0 if controls is None else self.diffusion_head.action_projection(action - self.null_action)
        return (
            self.backbone_context_tokens(video, audio, start, self.backbone_action_projection(action)),
            self.diffusion_head.context_tokens(video, audio, start, head_action),
        )

    def prepare_conditioning(
        self,
        noisy_video: Tensor,
        noisy_audio: Tensor,
        context_video: Tensor,
        context_audio: Tensor,
        context_controls: Tensor | None,
    ) -> RolloutConditioning:
        """
        Prepare the mask and per-layer history projections once for a forecast.

        Reuse them while the noisy future changes. A different opening, control history or forecast shape
        needs fresh conditioning.

        @param: noisy_video - Future video state defining the mask shape. (Tensor)
        @param: noisy_audio - Future audio state defining the channel count. (Tensor)
        @param: context_video - Observed patch vectors. (Tensor)
        @param: context_audio - Observed sound features. (Tensor)
        @param: context_controls - Optional actions for the observed frames. (Tensor | None)

        Returns:
            RolloutConditioning - Frame mask and cached attention keys and values for both stacks.
        """
        backbone, head = self.context_tokens(context_video, context_audio, context_controls)
        return RolloutConditioning(
            self.frame_mask(noisy_video, noisy_audio),
            tuple(block.prepare_context(backbone) for block in self.backbone_blocks),
            tuple(block.prepare_context(head) for block in self.diffusion_head.blocks),
        )

    def forward(
        self,
        noisy_video: Tensor,
        noisy_audio: Tensor,
        video_time: Tensor,
        context_video: Tensor,
        context_audio: Tensor,
        context_noise: Tensor | None = None,
        target_controls: Tensor | None = None,
        context_controls: Tensor | None = None,
        audio_time: Tensor | None = None,
        conditioning: RolloutConditioning | None = None,
    ) -> tuple[Tensor, Tensor]:
        """
        Estimate both velocities at the given noise levels.

        @param: noisy_video - Noisy future patch offsets. (Tensor)
        @param: noisy_audio - Noisy future audio features. (Tensor)
        @param: video_time - Video interpolation time per example. (Tensor)
        @param: context_video - Observed patch vectors. (Tensor)
        @param: context_audio - Observed audio features. (Tensor)
        @param: context_noise - Optional noise level applied to the opening. (Tensor | None)
        @param: target_controls - Optional controls for the predicted frames. (Tensor | None)
        @param: context_controls - Optional controls for the opening. (Tensor | None)
        @param: audio_time - Separate audio interpolation time, or None to reuse video time. (Tensor |
            None)
        @param: conditioning - Cached history projections and mask for this opening. (RolloutConditioning
            | None)

        Returns:
            tuple[Tensor, Tensor] - Video and audio velocity estimates shaped like the noisy inputs.
        """
        patches = noisy_video.shape[2]
        if conditioning is None:
            mask = self.frame_mask(noisy_video, noisy_audio)
            backbone_context, head_context = self.context_tokens(context_video, context_audio, context_controls)
        else:
            mask = conditioning.mask
        if audio_time is None:
            audio_time = video_time
        if context_noise is None:
            context_noise = torch.zeros_like(video_time)
        condition = (
            self.start_time_embedding(self.noise_time_projection(video_time))
            + self.duration_embedding(self.noise_time_projection(audio_time - video_time))
            + self.context_noise_embedding(self.noise_time_projection(context_noise))
        )
        action = self.embed_controls(target_controls)
        grid = self.backbone_target_tokens(noisy_video, noisy_audio, 0, self.backbone_action_projection(action))
        checkpointed = self.activation_checkpointing and torch.is_grad_enabled()
        backbone_condition = rearrange(condition, "batch hidden -> batch 1 1 hidden")
        for index, block in enumerate(self.backbone_blocks):
            context = backbone_context if conditioning is None else conditioning.backbone[index]
            arguments = (grid, context, backbone_condition, mask)
            grid = checkpoint(block, *arguments, use_reentrant=False) if checkpointed else block(*arguments)
        head = self.diffusion_head
        head_condition = head.condition_projection(functional.silu(grid + backbone_condition))
        grid = head.target_tokens(noisy_video, noisy_audio, 0, head.action_projection(action))
        for index, block in enumerate(head.blocks):
            context = head_context if conditioning is None else conditioning.head[index]
            arguments = (grid, context, head_condition, mask)
            grid = checkpoint(block, *arguments, use_reentrant=False) if checkpointed else block(*arguments)
        video = head.video_output(grid[:, :, :patches], head_condition[:, :, :patches])
        audio = head.audio_output(grid[:, :, patches:], head_condition[:, :, patches:])
        audio = rearrange(audio, "batch time token feature -> batch time (token feature)")
        # Convert an endpoint estimate into velocity while bounding amplification near the end of the path.
        video_remaining = (1.0 - video_time).clamp_min(0.05)
        audio_remaining = (1.0 - audio_time).clamp_min(0.05)
        return (
            (video - noisy_video) / rearrange(video_remaining, "batch -> batch 1 1 1"),
            (audio - noisy_audio) / rearrange(audio_remaining, "batch -> batch 1 1"),
        )


@torch.no_grad()
def sample_flow(
    predictor: FlowPredictor,
    video_state: Tensor,
    audio_state: Tensor,
    context_video: Tensor,
    context_audio: Tensor,
    steps: int,
    shift: float,
    target_controls: Tensor | None = None,
    context_controls: Tensor | None = None,
    audio_time_shift: float | None = None,
) -> tuple[Tensor, Tensor]:
    """
    Run Euler steps and add the last observed frame back to the video.

    The two schedules start from noise and share the same observed history. The solver reuses the
    history projections across steps. Video states are offsets until the final addition, while audio
    states are absolute.

    @param: predictor - Network estimating the two velocities. (FlowPredictor)
    @param: video_state - Initial noise for future video offsets. (Tensor)
    @param: audio_state - Initial noise for future audio features. (Tensor)
    @param: context_video - Observed patches including the reference frame. (Tensor)
    @param: context_audio - Audio features for the same opening. (Tensor)
    @param: steps - Euler integration steps. (int)
    @param: shift - Video schedule shift. (float)
    @param: target_controls - Optional actions during the forecast. (Tensor | None)
    @param: context_controls - Optional actions during the opening. (Tensor | None)
    @param: audio_time_shift - Audio schedule shift, defaulting to the video shift. (float | None)

    Returns:
        tuple[Tensor, Tensor] - Absolute video patch features and audio features for the forecast window.
    """
    noise_levels = torch.linspace(1.0, 0.0, steps + 1)[:-1].tolist()
    video_scheduler = FlowMatchEulerDiscreteScheduler(shift=shift)
    audio_scheduler = FlowMatchEulerDiscreteScheduler(shift=shift if audio_time_shift is None else audio_time_shift)
    for scheduler in (video_scheduler, audio_scheduler):
        scheduler.set_timesteps(sigmas=noise_levels, device=video_state.device)
    conditioning = predictor.prepare_conditioning(
        video_state, audio_state, context_video, context_audio, context_controls
    )
    for index, timestep in enumerate(video_scheduler.timesteps):
        video_time = (1 - video_scheduler.sigmas[index]).expand(len(video_state))
        audio_time = (1 - audio_scheduler.sigmas[index]).expand(len(audio_state))
        video_velocity, audio_velocity = predictor(
            video_state,
            audio_state,
            video_time,
            context_video,
            context_audio,
            target_controls=target_controls,
            audio_time=audio_time,
            conditioning=conditioning,
        )
        # Scheduler sigma decreases as model time increases, reversing the velocity sign.
        video_state = video_scheduler.step(-video_velocity.float(), timestep, video_state).prev_sample
        audio_state = audio_scheduler.step(
            -audio_velocity.float(), audio_scheduler.timesteps[index], audio_state
        ).prev_sample
    return video_state + context_video[:, -1:], audio_state
