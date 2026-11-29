import torch
from beartype import beartype
from diffusers.models.embeddings import GaussianFourierProjection
from einops import einsum, rearrange, reduce, repeat
from jaxtyping import Float, jaxtyped
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import BlockMask, create_block_mask
from torch.utils.checkpoint import checkpoint
from models.ddt import AdaptiveOutputProjection
from models.model_types import AttentionBackend, AudioTokenConfig, MixtureOfStatesConfig, WorldModelConfig
from models.tokens import AudioVisualTokenProjector
from models.transformers import AdaptiveAttentionBlock
from models.world_model import time_embedding


class FrameCausalRule:
    def __init__(self, query_frames: Tensor, key_frames: Tensor) -> None:
        self.query_frames = query_frames
        self.key_frames = key_frames

    def __call__(self, batch_index: Tensor, head_index: Tensor, query_index: Tensor, key_index: Tensor) -> Tensor:
        return self.query_frames[query_index] >= self.key_frames[key_index]


def frame_causal_mask(
    steps: int, tokens_per_step: int, backend: AttentionBackend, device: torch.device
) -> Tensor | BlockMask:
    frames = repeat(torch.arange(steps, device=device), "time -> (time token)", token=tokens_per_step)
    rule = FrameCausalRule(frames, frames)
    if backend == "sdpa":
        positions = torch.arange(frames.shape[0], device=device)
        return rule(positions, positions, positions[:, None], positions[None, :])
    return create_block_mask(rule, None, None, frames.shape[0], frames.shape[0], device=device)


def run_block(
    block: AdaptiveAttentionBlock,
    tokens: Tensor,
    context: Tensor,
    condition: Tensor,
    mask: Tensor | BlockMask,
    history: Tensor | None,
    checkpointed: bool,
) -> Tensor:
    if checkpointed and torch.is_grad_enabled():
        return checkpoint(block, tokens, context, condition, mask, None, history, use_reentrant=False)
    return block(tokens, context, condition, mask, None, history)


def tower(dimension: int, heads: int, layers: int, config: WorldModelConfig) -> nn.ModuleList:
    return nn.ModuleList(
        AdaptiveAttentionBlock(dimension, heads, config.mlp_ratio, config.attention_backend)
        for layer_index in range(layers)
    )


@jaxtyped(typechecker=beartype)
def sparse_routing(
    logits: Float[Tensor, "batch token video_layer audio_layer"], settings: MixtureOfStatesConfig, training: bool
) -> Float[Tensor, "batch token video_layer audio_layer"]:
    scores = logits.float()
    chosen = scores.topk(settings.top_k, dim=-1).indices
    if training and settings.exploration > 0:
        random = torch.rand_like(scores).topk(settings.top_k, dim=-1).indices
        explore = torch.rand(scores.shape[:-1], device=scores.device) < settings.exploration
        chosen = torch.where(explore[..., None], random, chosen)
    weights = scores.gather(-1, chosen).softmax(dim=-1)
    return torch.zeros_like(scores).scatter(-1, chosen, weights).to(logits.dtype)


class MixtureOfStatesHead(nn.Module):
    def __init__(
        self, video_dimension: int, audio_dimension: int, audio_tokens: AudioTokenConfig, config: WorldModelConfig
    ) -> None:
        super().__init__()
        hidden, stage = config.diffusion_head.hidden_dimension, config.diffusion_head
        self.activation_checkpointing = False
        self.audio_tokens = audio_tokens
        self.target_tokens = AudioVisualTokenProjector(
            video_dimension, audio_dimension, hidden, config.spatial_grid, audio_tokens
        )
        self.context_tokens = AudioVisualTokenProjector(
            video_dimension, audio_dimension, hidden, config.spatial_grid, audio_tokens
        )
        self.action_projection = nn.Linear(config.action_dimension, hidden, bias=False)
        self.condition_projection = nn.Linear(config.backbone.hidden_dimension, hidden)
        self.video_blocks = tower(hidden, stage.heads, stage.layers, config)
        self.audio_blocks = tower(hidden, stage.heads, stage.layers, config)
        self.video_output = AdaptiveOutputProjection(hidden, video_dimension)
        self.audio_output = AdaptiveOutputProjection(hidden, audio_dimension // audio_tokens.tokens_per_step)

    def forward(
        self,
        noisy_video: Tensor,
        noisy_audio: Tensor,
        context_video: Tensor,
        context_audio: Tensor,
        target_actions: Tensor,
        backbone_targets: Tensor,
        backbone_condition: Tensor,
        video_mask: Tensor | BlockMask,
        audio_mask: Tensor | BlockMask,
    ) -> tuple[Tensor, Tensor]:
        steps, patches = noisy_video.shape[1], noisy_video.shape[2]
        context_steps = context_video.shape[1]
        history_steps = context_audio.shape[1] - context_steps
        targets = rearrange(
            self.target_tokens(noisy_video, noisy_audio, 0, self.action_projection(target_actions)),
            "batch (time token) hidden -> batch time token hidden",
            time=steps,
        )
        context = rearrange(
            self.context_tokens(context_video, context_audio[:, history_steps:], -context_steps),
            "batch (time token) hidden -> batch time token hidden",
            time=context_steps,
        )
        history = (
            self.context_tokens.history_tokens(context_audio[:, :history_steps], -context_audio.shape[1])
            if history_steps
            else None
        )
        condition = rearrange(
            self.condition_projection(
                F.silu(backbone_targets + rearrange(backbone_condition, "batch hidden -> batch 1 hidden"))
            ),
            "batch (time token) hidden -> batch time token hidden",
            time=steps,
        )
        outputs = []
        for blocks, part, mask, extra, projection in (
            (self.video_blocks, slice(0, patches), video_mask, None, self.video_output),
            (self.audio_blocks, slice(patches, None), audio_mask, history, self.audio_output),
        ):
            tokens = rearrange(targets[:, :, part], "batch time token hidden -> batch (time token) hidden")
            own_condition = rearrange(condition[:, :, part], "batch time token hidden -> batch (time token) hidden")
            own_context = rearrange(context[:, :, part], "batch time token hidden -> batch (time token) hidden")
            for block in blocks:
                tokens = run_block(
                    block, tokens, own_context, own_condition, mask, extra, self.activation_checkpointing
                )
            outputs.append(projection(tokens, own_condition))
        video_velocity = rearrange(outputs[0], "batch (time patch) feature -> batch time patch feature", time=steps)
        audio_velocity = rearrange(outputs[1], "batch (time token) feature -> batch time (token feature)", time=steps)
        return video_velocity, audio_velocity


class MixtureOfStatesPredictor(nn.Module):
    def __init__(
        self, video_dimension: int, audio_dimension: int, audio_tokens: AudioTokenConfig, config: WorldModelConfig
    ) -> None:
        super().__init__()
        assert config.mixture_of_states is not None
        hidden, stage = config.backbone.hidden_dimension, config.backbone
        self.settings = config.mixture_of_states
        self.activation_checkpointing = False
        self.audio_tokens = audio_tokens
        self.attention_backend = config.attention_backend
        self.noise_time_projection = GaussianFourierProjection(hidden // 2, scale=1.0, set_W_to_weight=False, log=False)
        self.null_action = nn.Parameter(torch.zeros(config.action_dimension))
        self.backbone_target_tokens = AudioVisualTokenProjector(
            video_dimension, audio_dimension, hidden, config.spatial_grid, audio_tokens
        )
        self.backbone_context_tokens = AudioVisualTokenProjector(
            video_dimension, audio_dimension, hidden, config.spatial_grid, audio_tokens
        )
        self.backbone_action_projection = nn.Linear(config.action_dimension, hidden, bias=False)
        self.start_time_embedding = time_embedding(hidden)
        self.duration_embedding = time_embedding(hidden)
        self.context_noise_embedding = time_embedding(hidden)
        self.audio_blocks = tower(hidden, stage.heads, stage.layers, config)
        self.video_blocks = tower(hidden, stage.heads, stage.layers, config)
        self.router_blocks = tower(hidden, stage.heads, self.settings.router_layers, config)
        self.router_logits = nn.Linear(hidden, stage.layers * stage.layers)
        self.routed_norm = nn.RMSNorm(hidden, elementwise_affine=False)
        self.routed_projections = nn.ModuleList(nn.Linear(hidden, hidden) for layer_index in range(stage.layers))
        for projection in self.routed_projections:
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
        self.diffusion_head = MixtureOfStatesHead(video_dimension, audio_dimension, audio_tokens, config)
        self.last_routing: Tensor | None = None
        self.last_router_z: Tensor | None = None
        self.last_modal_share: Tensor | None = None

    @jaxtyped(typechecker=beartype)
    def flow_condition(
        self,
        start_time: Float[Tensor, "batch"],  # noqa: F821
        end_time: Float[Tensor, "batch"],  # noqa: F821
        context_noise: Float[Tensor, "batch"] | None,  # noqa: F821
    ) -> Float[Tensor, "batch hidden"]:
        level = torch.zeros_like(start_time) if context_noise is None else context_noise
        return (
            self.start_time_embedding(self.noise_time_projection(start_time))
            + self.duration_embedding(self.noise_time_projection(end_time - start_time))
            + self.context_noise_embedding(self.noise_time_projection(level))
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        noisy_video: Float[Tensor, "batch target_time patch video_feature"],
        noisy_audio: Float[Tensor, "batch target_time audio_feature"],
        start_time: Float[Tensor, "batch"],  # noqa: F821
        end_time: Float[Tensor, "batch"],  # noqa: F821
        context_video: Float[Tensor, "batch context_time patch video_feature"],
        context_audio: Float[Tensor, "batch audio_context_time audio_feature"],
        actions: Float[Tensor, "batch target_time action"],
        context_actions: Float[Tensor, "batch context_time action"],
        context_noise: Float[Tensor, "batch"] | None = None,  # noqa: F821
    ) -> tuple[
        Float[Tensor, "batch target_time patch video_feature"],
        Float[Tensor, "batch target_time audio_feature"],
    ]:
        assert torch.all(end_time >= start_time)
        steps, patches = noisy_video.shape[1], noisy_video.shape[2]
        audio_count, layers = self.audio_tokens.tokens_per_step, len(self.video_blocks)
        context_steps = context_video.shape[1]
        history_steps = context_audio.shape[1] - context_steps
        device, backend, checkpointed = noisy_video.device, self.attention_backend, self.activation_checkpointing
        condition = self.flow_condition(start_time, end_time, context_noise)
        global_condition = rearrange(condition, "batch hidden -> batch 1 hidden")
        targets = rearrange(
            self.backbone_target_tokens(noisy_video, noisy_audio, 0, self.backbone_action_projection(actions)),
            "batch (time token) hidden -> batch time token hidden",
            time=steps,
        )
        context = rearrange(
            self.backbone_context_tokens(
                context_video,
                context_audio[:, history_steps:],
                -context_steps,
                self.backbone_action_projection(context_actions),
            ),
            "batch (time token) hidden -> batch time token hidden",
            time=context_steps,
        )
        video_context = rearrange(context[:, :, :patches], "batch time token hidden -> batch (time token) hidden")
        audio_context = rearrange(context[:, :, patches:], "batch time token hidden -> batch (time token) hidden")
        history = (
            self.backbone_context_tokens.history_tokens(context_audio[:, :history_steps], -context_audio.shape[1])
            if history_steps
            else None
        )
        audio_mask = frame_causal_mask(steps, audio_count, backend, device)
        audio = rearrange(targets[:, :, patches:], "batch time token hidden -> batch (time token) hidden")
        audio_states = []
        for block in self.audio_blocks:
            audio = run_block(block, audio, audio_context, global_condition, audio_mask, history, checkpointed)
            audio_states.append(audio)
        router = rearrange(
            torch.cat(
                (
                    targets[:, :, patches:],
                    reduce(targets[:, :, :patches], "batch time patch hidden -> batch time 1 hidden", "mean"),
                ),
                dim=2,
            ),
            "batch time token hidden -> batch (time token) hidden",
        )
        router_mask = frame_causal_mask(steps, audio_count + 1, backend, device)
        for block in self.router_blocks:
            router = run_block(block, router, audio_context, global_condition, router_mask, history, checkpointed)
        audio_router = rearrange(router, "batch (time token) hidden -> batch time token hidden", time=steps)
        logits = rearrange(
            self.router_logits(audio_router[:, :, :audio_count]),
            "batch time token (video_layer audio_layer) -> batch (time token) video_layer audio_layer",
            video_layer=layers,
        )
        routing = sparse_routing(logits, self.settings, self.training)
        self.last_router_z = logits.float().logsumexp(dim=-1).square().mean()
        self.last_routing = reduce(
            routing.detach().float(), "batch token video_layer audio_layer -> video_layer audio_layer", "mean"
        )
        winners = reduce(
            F.one_hot(routing.detach().argmax(dim=-1), layers).float(),
            "batch token video_layer audio_layer -> video_layer audio_layer",
            "mean",
        )
        self.last_modal_share = winners.max(dim=-1).values.mean()
        routed = einsum(
            routing,
            self.routed_norm(torch.stack(audio_states)),
            "batch token video_layer audio_layer, audio_layer batch token hidden -> video_layer batch token hidden",
        )
        video_mask = frame_causal_mask(steps, patches + audio_count, backend, device)
        video = targets[:, :, :patches]
        for index, block in enumerate(self.video_blocks):
            injected = rearrange(
                self.routed_projections[index](routed[index]),
                "batch (time token) hidden -> batch time token hidden",
                time=steps,
            )
            sequence = rearrange(
                torch.cat((video, injected), dim=2), "batch time token hidden -> batch (time token) hidden"
            )
            sequence = run_block(block, sequence, video_context, global_condition, video_mask, None, checkpointed)
            video = rearrange(sequence, "batch (time token) hidden -> batch time token hidden", time=steps)[
                :, :, :patches
            ]
        backbone = rearrange(
            torch.cat(
                (video, rearrange(audio, "batch (time token) hidden -> batch time token hidden", time=steps)), dim=2
            ),
            "batch time token hidden -> batch (time token) hidden",
        )
        video_output, audio_output = self.diffusion_head(
            noisy_video,
            noisy_audio,
            context_video,
            context_audio,
            actions,
            backbone,
            condition,
            frame_causal_mask(steps, patches, backend, device),
            audio_mask,
        )
        remaining = (1.0 - start_time).clamp_min(0.05)
        return (
            (video_output - noisy_video) / rearrange(remaining, "batch -> batch 1 1 1"),
            (audio_output - noisy_audio) / rearrange(remaining, "batch -> batch 1 1"),
        )
