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
from diffusers.training_utils import compute_density_for_timestep_sampling
from einops import rearrange, reduce, repeat
from torch import Tensor, nn
from torch.nn import functional
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from torch.utils.checkpoint import checkpoint
from configs.schema import WorldModelConfig


@dataclass(frozen=True)
class AttentionContext:
    keys: Tensor
    values: Tensor


@dataclass(frozen=True)
class RolloutConditioning:
    mask: Tensor | BlockMask
    backbone: tuple[AttentionContext, ...]
    head: tuple[AttentionContext, ...]


def attention_backend() -> str:
    if not torch.cuda.is_available():
        return "sdpa"
    match torch.cuda.get_device_capability(torch.cuda.current_device())[0]:
        case 8 | 10 | 12:
            return "flex"
        case 9:
            return "flex_flash"
        case _:
            return "sdpa"


def modulation(dimension: int, outputs: int) -> nn.Sequential:
    layer = nn.Linear(dimension, outputs)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return nn.Sequential(nn.SiLU(), layer)


class Attention(nn.Module):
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

    def prepare_context(self, context: Tensor) -> AttentionContext:
        return AttentionContext(self.project(context, "key"), self.project(context, "value"))

    def forward(self, query: Tensor, context: Tensor | AttentionContext, mask: Tensor | BlockMask | None) -> Tensor:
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
    def __init__(self, dimension: int, heads: int, mlp_ratio: float, patches: int, backend: str) -> None:
        super().__init__()
        self.patches = patches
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

    def prepare_context(self, context: Tensor) -> AttentionContext:
        return self.cross_attention.prepare_context(self.modality(context, self.context_norm, "context_norm"))

    def forward(
        self, grid: Tensor, context: Tensor | AttentionContext, condition: Tensor, mask: Tensor | BlockMask
    ) -> Tensor:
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
        if isinstance(context, Tensor):
            context = self.prepare_context(context)
        grid = grid + cross_gate * self.cross_attention(crossed, context, None)
        fed = self.feed_forward_norm(grid) * (1 + feed_scale) + feed_shift
        return grid + feed_gate * self.modality(fed, self.feed_forward, "feed_forward")


class Tokens(nn.Module):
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
    def __init__(self, video_dimension: int, audio_dimension: int, channels: int, config: WorldModelConfig) -> None:
        super().__init__()
        hidden, grid = config.backbone.hidden_dimension, config.spatial_grid
        patches = grid[0] * grid[1]
        self.activation_checkpointing = False
        backend = attention_backend() if config.attention_backend == "auto" else config.attention_backend
        self.backend = backend
        self.noise_time_projection = GaussianFourierProjection(hidden // 2, scale=1.0, set_W_to_weight=False, log=False)
        self.null_action = nn.Parameter(torch.zeros(config.action_dimension))
        self.control_settings = config.recorded_controls
        if self.control_settings is not None:
            scales = self.control_settings.axis_scales
            self.register_buffer("axis_scales", torch.tensor(scales), persistent=False)
            self.control_adapter = nn.Linear(self.control_settings.buttons + len(scales), config.action_dimension)
            nn.init.zeros_(self.control_adapter.weight)
            nn.init.zeros_(self.control_adapter.bias)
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

    def embed_controls(self, controls: Tensor | None) -> Tensor:
        if controls is None:
            return self.null_action
        assert self.control_settings is not None, "Configure recorded controls to condition on actions"
        if self.control_settings.validity_flag:
            valid, controls = controls[..., :1], controls[..., 1:]
        else:
            valid = 1.0
        buttons = controls[..., : self.control_settings.buttons]
        axes = torch.asinh(controls[..., self.control_settings.buttons :] / self.axis_scales)
        action = self.control_adapter(torch.cat((buttons, axes), dim=-1)) * valid + self.null_action
        return rearrange(action, "batch time feature -> batch time 1 feature")

    def frame_mask(self, video: Tensor, audio: Tensor) -> Tensor | BlockMask:
        steps, patches = video.shape[1:3]
        tokens = patches + audio.shape[-1] // self.backbone_target_tokens.audio_projection.in_features
        if self.backend == "sdpa":
            frames = repeat(torch.arange(steps, device=video.device), "time -> (time token)", token=tokens)
            return frames[:, None] >= frames[None, :]

        block_size = 128
        length = steps * tokens
        starts = torch.arange(0, length, block_size, device=video.device)
        ends = starts + block_size - 1
        first_frame = starts // tokens
        last_frame = ends.clamp_max(length - 1) // tokens
        complete_blocks = ends < length
        # A query can attend to its own frame and earlier frames. Only blocks crossing that boundary need a mask.
        nonempty = last_frame[:, None] >= first_frame[None, :]
        full = (first_frame[:, None] >= last_frame[None, :]) & complete_blocks[:, None] & complete_blocks[None, :]
        partial = nonempty & ~full

        def frame_causal(batch: Tensor, head: Tensor, query: Tensor, key: Tensor) -> Tensor:
            return query // tokens >= key // tokens

        return BlockMask.from_kv_blocks(
            partial.sum(dim=-1, dtype=torch.int32)[None, None],
            partial.int().argsort(dim=-1, descending=True, stable=True).int()[None, None],
            full.sum(dim=-1, dtype=torch.int32)[None, None],
            full.int().argsort(dim=-1, descending=True, stable=True).int()[None, None],
            BLOCK_SIZE=block_size,
            mask_mod=frame_causal,
            seq_lengths=(length, length),
        )

    def context_tokens(self, video: Tensor, audio: Tensor, controls: Tensor | None) -> tuple[Tensor, Tensor]:
        # Number the context frames up to minus one. The first target frame starts at zero.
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
        start_time: Tensor,
        context_video: Tensor,
        context_audio: Tensor,
        context_noise: Tensor | None = None,
        target_controls: Tensor | None = None,
        context_controls: Tensor | None = None,
        audio_time: Tensor | None = None,
        conditioning: RolloutConditioning | None = None,
    ) -> tuple[Tensor, Tensor]:
        patches = noisy_video.shape[2]
        if conditioning is None:
            mask = self.frame_mask(noisy_video, noisy_audio)
            backbone_context, head_context = self.context_tokens(context_video, context_audio, context_controls)
        else:
            mask = conditioning.mask
        level = torch.zeros_like(start_time) if context_noise is None else context_noise
        # Encode the audio clock as an offset from video. Zero preserves shared-time conditioning.
        audio_offset = torch.zeros_like(start_time) if audio_time is None else audio_time - start_time
        condition = (
            self.start_time_embedding(self.noise_time_projection(start_time))
            + self.duration_embedding(self.noise_time_projection(audio_offset))
            + self.context_noise_embedding(self.noise_time_projection(level))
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
        # The head embeds the noisy latents again and receives backbone features through its modulation.
        head_condition = head.condition_projection(functional.silu(grid + backbone_condition))
        grid = head.target_tokens(noisy_video, noisy_audio, 0, head.action_projection(action))
        for index, block in enumerate(head.blocks):
            context = head_context if conditioning is None else conditioning.head[index]
            arguments = (grid, context, head_condition, mask)
            grid = checkpoint(block, *arguments, use_reentrant=False) if checkpointed else block(*arguments)
        video = head.video_output(grid[:, :, :patches], head_condition[:, :, :patches])
        audio = head.audio_output(grid[:, :, patches:], head_condition[:, :, patches:])
        audio = rearrange(audio, "batch time token feature -> batch time (token feature)")
        # Convert the clean estimate to velocity. Bound the denominator near the clean endpoint.
        remaining = (1.0 - start_time).clamp_min(0.05)
        audio_remaining = remaining if audio_time is None else (1.0 - audio_time).clamp_min(0.05)
        return (
            (video - noisy_video) / rearrange(remaining, "batch -> batch 1 1 1"),
            (audio - noisy_audio) / rearrange(audio_remaining, "batch -> batch 1 1"),
        )


def draw_flow_time(reference: Tensor, shift: float) -> Tensor:
    time = compute_density_for_timestep_sampling("logit_normal", reference.shape[0], 0.0, 1.0, device=reference.device)
    return time / (shift - (shift - 1.0) * time)


def flow_terms(
    predictor: FlowPredictor,
    video: Tensor,
    audio: Tensor,
    context_steps: int,
    shift: float,
    context_noise_level: float,
    audio_mask: Tensor,
    controls: Tensor | None = None,
    context_audio_mask: Tensor | None = None,
    audio_time_shift: float | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    context_video, context_audio = video[:, :context_steps].detach(), audio[:, :context_steps].detach()
    target_video = video[:, context_steps:].detach() - context_video[:, -1:]
    target_audio = audio[:, context_steps:].detach()
    time = draw_flow_time(video, shift)
    audio_clock = None if audio_time_shift is None else draw_flow_time(audio, audio_time_shift)
    video_noise, audio_noise = torch.randn_like(target_video), torch.randn_like(target_audio)
    video_time = rearrange(time, "b -> b 1 1 1")
    audio_time = rearrange(time if audio_clock is None else audio_clock, "b -> b 1 1")
    video_state = (1.0 - video_time) * video_noise + video_time * target_video
    audio_state = (1.0 - audio_time) * audio_noise + audio_time * target_audio
    context_noise = None
    if context_noise_level > 0:
        # Corrupt both context modalities at the same level. Keep the video reference from before this corruption.
        context_noise = context_noise_level * torch.rand(video.shape[0], device=video.device, dtype=video.dtype)
        video_level, audio_level = rearrange(context_noise, "b -> b 1 1 1"), rearrange(context_noise, "b -> b 1 1")
        context_video = (1.0 - video_level) * context_video + video_level * torch.randn_like(context_video)
        context_audio = (1.0 - audio_level) * context_audio + audio_level * torch.randn_like(context_audio)
    if context_audio_mask is not None:
        context_audio = context_audio * context_audio_mask
    video_velocity, audio_velocity = predictor(
        video_state,
        audio_state,
        time,
        context_video,
        context_audio,
        context_noise,
        target_controls=None if controls is None else controls[:, context_steps:],
        context_controls=None if controls is None else controls[:, :context_steps],
        audio_time=audio_clock,
    )
    video_error = (video_velocity.float() - (target_video - video_noise).float()).square()
    step_error = reduce(video_error, "batch time patch feature -> time", "mean")
    video_loss = step_error.mean()
    audio_error = (audio_velocity.float() - (target_audio - audio_noise).float()).square()
    audio_loss = (audio_error * audio_mask).mean() / audio_mask.mean()
    return video_loss + audio_loss, video_loss, audio_loss


@torch.no_grad()
def sample(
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
    noise_levels = torch.linspace(1.0, 0.0, steps + 1)[:-1].tolist()
    video_scheduler = FlowMatchEulerDiscreteScheduler(shift=shift)
    audio_scheduler = FlowMatchEulerDiscreteScheduler(shift=shift if audio_time_shift is None else audio_time_shift)
    for scheduler in (video_scheduler, audio_scheduler):
        scheduler.set_timesteps(sigmas=noise_levels, device=video_state.device)
    conditioning = predictor.prepare_conditioning(
        video_state, audio_state, context_video, context_audio, context_controls
    )
    for index, timestep in enumerate(video_scheduler.timesteps):
        time = (1.0 - video_scheduler.sigmas[index]).expand(video_state.shape[0])
        audio_time = (
            None if audio_time_shift is None else (1.0 - audio_scheduler.sigmas[index]).expand(audio_state.shape[0])
        )
        video_velocity, audio_velocity = predictor(
            video_state,
            audio_state,
            time,
            context_video,
            context_audio,
            target_controls=target_controls,
            audio_time=audio_time,
            conditioning=conditioning,
        )
        video_state = video_scheduler.step(-video_velocity.float(), timestep, video_state).prev_sample
        audio_state = audio_scheduler.step(
            -audio_velocity.float(), audio_scheduler.timesteps[index], audio_state
        ).prev_sample
    return video_state + context_video[:, -1:], audio_state
