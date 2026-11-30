import torch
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
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
from torch.utils.checkpoint import checkpoint
from configs.schema import WorldModelConfig
from utils.determine_attn_backend import figure_out_backend


def modulation(dimension: int, outputs: int) -> nn.Sequential:
    """Create a projection that starts with zero shifts, scales, and gates."""
    layer = nn.Linear(dimension, outputs)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return nn.Sequential(nn.SiLU(), layer)


class Attention(nn.Module):
    """Attend across both modalities with separate audio and video projections."""

    def __init__(self, dimension: int, heads: int, patches: int, backend: str) -> None:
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
            {
                "query": nn.Linear(dimension, dimension),
                "key": nn.Linear(dimension, dimension),
                "value": nn.Linear(dimension, dimension),
                "output": nn.Linear(dimension, dimension),
                "query_norm": nn.RMSNorm(head_dimension),
                "key_norm": nn.RMSNorm(head_dimension),
            }
        )

    def project(self, grid: Tensor, name: str) -> Tensor:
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

    def forward(self, query: Tensor, context: Tensor, mask: Tensor | BlockMask | None) -> Tensor:
        queries, keys, values = (
            rearrange(tokens, "batch time token (head channel) -> batch head (time token) channel", head=self.heads)
            for tokens in (self.project(query, "query"), self.project(context, "key"), self.project(context, "value"))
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
    """Apply conditioned self-attention, cross-attention, and feed-forward updates."""

    def __init__(self, dimension: int, heads: int, mlp_ratio: float, patches: int, backend: str) -> None:
        super().__init__()
        self.patches = patches
        # SwiGLU uses three projections. Reduce their common hidden width to preserve the approximate parameter count.
        feed_forward_hidden = int(2 * dimension * mlp_ratio / 3)
        self.self_attention = Attention(dimension, heads, patches, backend)
        self.cross_attention = Attention(dimension, heads, patches, backend)
        self.feed_forward = FeedForward(dimension, inner_dim=feed_forward_hidden, activation_fn="swiglu")
        self.self_norm = nn.RMSNorm(dimension, elementwise_affine=False)
        self.cross_norm = nn.RMSNorm(dimension, elementwise_affine=False)
        self.feed_forward_norm = nn.RMSNorm(dimension, elementwise_affine=False)
        self.context_norm = nn.RMSNorm(dimension)
        self.modulation = modulation(dimension, dimension * 9)
        self.audio_layers = nn.ModuleDict(
            {
                "feed_forward": FeedForward(dimension, inner_dim=feed_forward_hidden, activation_fn="swiglu"),
                "context_norm": nn.RMSNorm(dimension),
                "modulation": modulation(dimension, dimension * 9),
            }
        )

    def modality(self, grid: Tensor, video: nn.Module, name: str) -> Tensor:
        patches = self.patches
        return torch.cat((video(grid[:, :, :patches]), self.audio_layers[name](grid[:, :, patches:])), dim=2)

    def forward(self, grid: Tensor, context: Tensor, condition: Tensor, mask: Tensor | BlockMask) -> Tensor:
        condition = condition.expand(-1, -1, grid.shape[2], -1) if condition.shape[2] == 1 else condition
        (
            self_shift,
            self_scale,
            self_gate,
            cross_shift,
            cross_scale,
            cross_gate,
            feed_shift,
            feed_scale,
            feed_gate,
        ) = self.modality(condition, self.modulation, "modulation").chunk(9, dim=-1)
        # Zero-initialized gates let the block start as an identity map.
        attended = self.self_norm(grid) * (1 + self_scale) + self_shift
        grid = grid + self_gate * self.self_attention(attended, attended, mask)
        crossed = self.cross_norm(grid) * (1 + cross_scale) + cross_shift
        grid = grid + cross_gate * self.cross_attention(
            crossed, self.modality(context, self.context_norm, "context_norm"), None
        )
        fed = self.feed_forward_norm(grid) * (1 + feed_scale) + feed_shift
        return grid + feed_gate * self.modality(fed, self.feed_forward, "feed_forward")


class Tokens(nn.Module):
    """Pack each time step as a video patch grid followed by audio channel tokens."""

    def __init__(
        self, video_dimension: int, audio_dimension: int, hidden: int, grid: tuple[int, int], channels: int
    ) -> None:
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
        steps = video.shape[1]
        frames = rearrange(
            get_timestep_embedding(
                torch.arange(start, start + steps, device=video.device).float(), self.hidden, flip_sin_to_cos=True
            ),
            "time hidden -> 1 time 1 hidden",
        )
        video_tokens = self.video_projection(video) + self.modality_embedding.weight[0] + frames + action
        video_tokens = video_tokens + rearrange(self.spatial_positions.to(video), "patch hidden -> 1 1 patch hidden")
        audio = rearrange(audio, "batch time (channel feature) -> batch time channel feature", channel=self.channels)
        audio_tokens = (
            self.audio_projection(audio)
            + self.modality_embedding.weight[1]
            + frames
            + rearrange(self.channel_positions, "channel hidden -> 1 1 channel hidden")
            + action
        )
        return torch.cat((video_tokens, audio_tokens), dim=2)


class OutputProjection(nn.Module):
    def __init__(self, hidden: int, outputs: int) -> None:
        super().__init__()
        self.normalization = nn.RMSNorm(hidden, elementwise_affine=False)
        self.modulation = modulation(hidden, hidden * 2)
        self.output_projection = nn.Linear(hidden, outputs)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, tokens: Tensor, condition: Tensor) -> Tensor:
        shift, scale = self.modulation(condition).chunk(2, dim=-1)
        return self.output_projection(self.normalization(tokens) * (1 + scale) + shift)


class FlowPredictor(nn.Module):
    """Predict joint flow velocities with a backbone and a conditioned diffusion head."""

    def __init__(self, video_dimension: int, audio_dimension: int, channels: int, config: WorldModelConfig) -> None:
        super().__init__()
        hidden, grid = config.backbone.hidden_dimension, config.spatial_grid
        patches = grid[0] * grid[1]
        self.activation_checkpointing = False
        backend = figure_out_backend() if config.attention_backend == "auto" else config.attention_backend
        self.backend = backend
        self.noise_time_projection = GaussianFourierProjection(hidden // 2, scale=1.0, set_W_to_weight=False, log=False)
        self.null_action = nn.Parameter(torch.zeros(config.action_dimension))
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

    def forward(
        self,
        noisy_video: Tensor,
        noisy_audio: Tensor,
        start_time: Tensor,
        context_video: Tensor,
        context_audio: Tensor,
        context_noise: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return video and audio velocities in the shapes of the noisy inputs.

        Start time is one flow time per clip. Zero means pure noise and one
        means clean. Context noise is the optional corruption level per clip.
        """
        steps, patches = noisy_video.shape[1], noisy_video.shape[2]
        tokens = patches + noisy_audio.shape[-1] // self.backbone_target_tokens.audio_projection.in_features
        device = noisy_video.device
        # Permit attention among all tokens in the same frame and to all earlier frames.
        frames = repeat(torch.arange(steps, device=device), "time -> (time token)", token=tokens)
        if self.backend == "sdpa":
            mask = frames[:, None] >= frames[None, :]
        else:
            mask = create_block_mask(
                lambda batch, head, query, key: frames[query] >= frames[key],
                None,
                None,
                len(frames),
                len(frames),
                device=device,
            )
        level = torch.zeros_like(start_time) if context_noise is None else context_noise
        condition = (
            self.start_time_embedding(self.noise_time_projection(start_time))
            + self.duration_embedding(self.noise_time_projection(torch.zeros_like(start_time)))
            + self.context_noise_embedding(self.noise_time_projection(level))
        )
        action = self.backbone_action_projection(self.null_action)
        # Number the context frames up to minus one. The first target frame starts at zero.
        grid = self.backbone_target_tokens(noisy_video, noisy_audio, 0, action)
        context = self.backbone_context_tokens(context_video, context_audio, -context_video.shape[1], action)
        checkpointed = self.activation_checkpointing and torch.is_grad_enabled()
        backbone_condition = rearrange(condition, "batch hidden -> batch 1 1 hidden")
        for block in self.backbone_blocks:
            arguments = (grid, context, backbone_condition, mask)
            grid = checkpoint(block, *arguments, use_reentrant=False) if checkpointed else block(*arguments)
        head = self.diffusion_head
        # The head embeds the noisy latents again and receives backbone features through its modulation.
        head_condition = head.condition_projection(functional.silu(grid + backbone_condition))
        grid = head.target_tokens(noisy_video, noisy_audio, 0, head.action_projection(self.null_action))
        context = head.context_tokens(context_video, context_audio, -context_video.shape[1])
        for block in head.blocks:
            arguments = (grid, context, head_condition, mask)
            grid = checkpoint(block, *arguments, use_reentrant=False) if checkpointed else block(*arguments)
        video = head.video_output(grid[:, :, :patches], head_condition[:, :, :patches])
        audio = head.audio_output(grid[:, :, patches:], head_condition[:, :, patches:])
        audio = rearrange(audio, "batch time token feature -> batch time (token feature)")
        # Convert the clean estimate to velocity. Bound the denominator near the clean endpoint.
        remaining = (1.0 - start_time).clamp_min(0.05)
        return (
            (video - noisy_video) / rearrange(remaining, "batch -> batch 1 1 1"),
            (audio - noisy_audio) / rearrange(remaining, "batch -> batch 1 1"),
        )
