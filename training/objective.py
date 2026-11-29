import math
from pathlib import Path
import torch
from beartype import beartype
from einops import rearrange, reduce
from jaxtyping import Float, Int, jaxtyped
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.func import functional_call
from data.control_types import ControlEncoderConfig, ControlLayout
from losses.flow import alternate_clean_video, flow_matching_terms
from losses.loss_types import FlowTerms
from losses.slim_lsd import slim_lsd_loss
from models.encoder_types import FrozenEncoderConfig
from models.inverse_dynamics import InverseDynamicsHead
from models.mixture_of_states import MixtureOfStatesPredictor
from models.model_types import AudioTokenConfig, WorldModelConfig
from models.normalization import AudioVisualNormalizer
from models.predictor_types import FlowPredictor
from models.recorded_controls import RecordedControlEncoder
from models.world_model import AudioVisualFlowPredictor
from training.training_types import (
    InverseDynamicsConfig,
    MirrorMarginConfig,
    ModalityDropoutConfig,
    ObjectiveConfig,
    ObjectiveMode,
    PretrainConfig,
    SlimLsdConfig,
)
from transport.flow import AudioVisualFlowTransport
from transport.transport_types import TimeDistributionConfig, TransportConfig


@jaxtyped(typechecker=beartype)
def inverse_dynamics_error(
    outputs: Float[Tensor, "batch time output"],
    keys: Float[Tensor, "batch time key"],
    axes: Float[Tensor, "batch time control_axis"],
    turn: Int[Tensor, "batch time"] | None,
) -> Float[Tensor, "batch"]:  # noqa: F821
    outputs = outputs.float()
    key_count = keys.shape[-1]
    turn_count = 0 if turn is None else 3
    key_error = nn.functional.binary_cross_entropy_with_logits(outputs[..., :key_count], keys, reduction="none")
    axis_error = (outputs[..., key_count + turn_count :] - axes).square()
    axis_total = reduce(axis_error, "batch time control_axis -> batch", "sum")
    error = reduce(key_error, "batch time key -> batch", "mean") + axis_total / (axes.shape[1] * max(axes.shape[2], 1))
    if turn is None:
        return error
    logits = rearrange(outputs[..., key_count : key_count + turn_count], "batch time turn -> batch turn time")
    turn_error = nn.functional.cross_entropy(logits, turn, reduction="none")
    return error + reduce(turn_error, "batch time -> batch", "mean")


@jaxtyped(typechecker=beartype)
def mirrored_future(
    actions: Float[Tensor, "batch time control"], context_steps: int, config: MirrorMarginConfig
) -> Float[Tensor, "batch time control"]:
    flipped = actions.clone()
    left, right = config.strafe_keys
    flipped[:, context_steps:, [left, right]] = actions[:, context_steps:, [right, left]]
    flipped[:, context_steps:, config.turn_index] = -actions[:, context_steps:, config.turn_index]
    return flipped


@jaxtyped(typechecker=beartype)
def clip_error(
    estimate: Float[Tensor, "batch time patch feature"], target: Float[Tensor, "batch time patch feature"]
) -> Float[Tensor, "batch"]:  # noqa: F821
    return reduce((estimate.float() - target.float()).square(), "batch time patch feature -> batch", "mean")


class WorldModelObjective(nn.Module):
    def __init__(
        self,
        predictor: FlowPredictor,
        transport: AudioVisualFlowTransport,
        context_steps: int,
        control_encoder: RecordedControlEncoder,
        normalizer: AudioVisualNormalizer,
        mode: ObjectiveMode,
        slim_lsd: SlimLsdConfig,
        audio_layout: AudioTokenConfig,
        audio_step_pooling: bool,
        spatial_audio_target: bool,
    ) -> None:
        super().__init__()
        self.predictor = predictor
        self.transport = transport
        self.context_steps = context_steps
        self.control_encoder = control_encoder
        self.normalizer = normalizer
        self.mode = mode
        self.video_weight = 0.0 if mode == "audio_only" else 1.0
        self.audio_weight = 0.0 if mode == "video_only" else 1.0
        self.audio_layout = audio_layout
        self.audio_step_pooling = audio_step_pooling
        self.scored_channels = audio_layout.channels if spatial_audio_target else min(2, audio_layout.channels)
        channel_mask = (torch.arange(audio_layout.channels) < self.scored_channels).float()
        token_features = predictor.audio_tokens.parts * predictor.backbone_target_tokens.audio_projection.in_features
        self.register_buffer(
            "audio_mask",
            rearrange(
                channel_mask[:, None, None].expand(-1, predictor.audio_tokens.frames_per_step, token_features),
                "channel phase feature -> (channel phase feature)",
            ).contiguous(),
            persistent=False,
        )
        self.slim_lsd = slim_lsd
        self.slim_lsd_weight = 0.0
        self.diagonal_fraction = 1.0
        self.action_dropout = 0.0
        self.modality_dropout = ModalityDropoutConfig()
        self.audio_history_steps = 0
        self.register_buffer("video_step_weights", torch.ones(1), persistent=False)
        self.inverse_dynamics_config = InverseDynamicsConfig()
        self.inverse_dynamics: InverseDynamicsHead | None = None
        self.mirror_margin = MirrorMarginConfig()

    def attach_inverse_dynamics(self, config: InverseDynamicsConfig, video_feature: int, patches: int) -> None:
        self.inverse_dynamics_config = config
        outputs = len(config.key_indices) + len(config.axis_indices) + (0 if config.turn_index is None else 3)
        self.inverse_dynamics = InverseDynamicsHead(video_feature, patches, outputs, config.hidden_dimension)

    def inverse_dynamics_terms(
        self,
        video: Tensor,
        clean_video: Tensor,
        time: Tensor,
        actions: Tensor,
        action_present: Tensor,
    ) -> dict[str, Tensor]:
        head, config, context_steps = self.inverse_dynamics, self.inverse_dynamics_config, self.context_steps
        assert head is not None
        future = actions[:, context_steps:].float()
        keys = (future[..., list(config.key_indices)] > 0).float()
        axes = torch.asinh(future[..., list(config.axis_indices)])
        turn = None
        if config.turn_index is not None:
            motion = future[..., config.turn_index]
            deadzone = config.turn_deadzone_counts
            turn = 1 + (motion > deadzone).long() - (motion < -deadzone).long()
        present = action_present.float()
        selected = present * (time.float() >= config.predicted_minimum_time).float()
        weights = selected * time.float() if config.predicted_time_weighting else selected
        target = video[:, context_steps:].detach()
        previous = video[:, context_steps - 1 : -1].detach()
        predicted_previous = torch.cat((video[:, context_steps - 1 : context_steps].detach(), clean_video[:, :-1]), 1)
        frozen = {name: parameter.detach() for name, parameter in head.named_parameters()}
        real = inverse_dynamics_error(head(previous, target), keys, axes, turn)
        predicted = inverse_dynamics_error(
            functional_call(head, frozen, (predicted_previous, clean_video)), keys, axes, turn
        )
        real_loss = (real * present).sum() / present.sum().clamp_min(1.0)
        predicted_loss = (predicted * weights).sum() / selected.sum().clamp_min(1.0)
        return {"real": real_loss, "predicted": predicted_loss}

    def routing_metrics(self) -> dict[str, Tensor]:
        if not isinstance(self.predictor, MixtureOfStatesPredictor) or self.predictor.last_routing is None:
            return {}
        routing = self.predictor.last_routing
        shares = routing / routing.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        layers = shares.shape[-1]
        entropy = -(shares * shares.clamp_min(1e-8).log()).sum(dim=-1) / math.log(layers)
        depth = (shares * torch.arange(layers, device=shares.device)).sum(dim=-1) / max(layers - 1, 1)
        return {
            "routing_entropy": entropy.mean(),
            "routing_depth": depth.mean(),
            "routing_weight": routing.sum(-1).mean(),
            "routing_modal_share": self.predictor.last_modal_share,
        }

    def mirror_margin_loss(
        self,
        video: Tensor,
        terms: FlowTerms,
        actions: Tensor,
        action_present: Tensor,
    ) -> Tensor:
        config, context_steps = self.mirror_margin, self.context_steps
        rows = max(1, int(video.shape[0] * config.batch_fraction))
        conditioned = self.encode_actions(mirrored_future(actions[:rows], context_steps, config), action_present[:rows])
        mirrored = alternate_clean_video(
            self.transport,
            self.predictor,
            terms,
            rows,
            video[:rows, :context_steps].detach(),
            conditioned[:, context_steps:],
            conditioned[:, :context_steps],
        )
        target = video[:rows, context_steps:].detach()
        recorded_error = clip_error(terms.clean_video[:rows], target)
        mirrored_error = clip_error(mirrored, target)
        net_turn = actions[:rows, context_steps:, config.turn_index].float().sum(dim=1).abs()
        eligible = action_present[:rows].float() * (net_turn >= config.minimum_turn_counts).float()
        hinge = nn.functional.relu(config.margin + recorded_error.log() - mirrored_error.log())
        return (hinge * eligible).sum() / eligible.sum().clamp_min(1.0)

    @jaxtyped(typechecker=beartype)
    def encode_actions(
        self,
        actions: Float[Tensor, "batch time control"],
        action_present: Int[Tensor, "batch"],  # noqa: F821
    ) -> Float[Tensor, "batch time action_feature"]:
        encoded = self.control_encoder(actions)
        null = self.predictor.null_action.to(encoded.dtype).expand_as(encoded)
        return torch.where(action_present[:, None, None].bool(), encoded, null)

    def prepare_audio(self, audio: Tensor) -> Tensor:
        if not self.audio_step_pooling:
            return audio
        return reduce(
            audio,
            "... (channel phase feature) -> ... (channel feature)",
            "mean",
            channel=self.audio_layout.channels,
            phase=self.audio_layout.frames_per_step,
        )

    def scored_audio(self, audio: Tensor) -> Tensor:
        channels = rearrange(audio, "... (channel rest) -> ... channel rest", channel=self.audio_layout.channels)
        return rearrange(channels[..., : self.scored_channels, :], "... channel rest -> ... (channel rest)")

    def silence(self, video: Tensor, audio: Tensor) -> tuple[Tensor, Tensor]:
        match self.mode:
            case "video_only":
                return video, torch.zeros_like(audio)
            case "audio_only":
                return torch.zeros_like(video), audio
            case "audio_visual":
                return video, audio

    @jaxtyped(typechecker=beartype)
    def drop_context(
        self,
        video: Float[Tensor, "batch time patch video_feature"],
        audio: Float[Tensor, "batch audio_time audio_feature"],
    ) -> tuple[Float[Tensor, "batch time patch video_feature"], Float[Tensor, "batch audio_time audio_feature"]]:
        dropout = self.modality_dropout
        if not self.training or dropout.audio_context + dropout.video_context <= 0:
            return video, audio
        draw = torch.rand(video.shape[0], device=video.device)
        audio_dropped = draw < dropout.audio_context
        video_dropped = (draw >= dropout.audio_context) & (draw < dropout.audio_context + dropout.video_context)
        video_steps = torch.arange(video.shape[1], device=video.device) < self.context_steps
        audio_steps = torch.arange(audio.shape[1], device=audio.device) < self.context_steps + self.audio_history_steps
        audio_keep = ~(audio_dropped[:, None] & audio_steps[None, :])
        video_keep = ~(video_dropped[:, None] & video_steps[None, :])
        return video * video_keep[:, :, None, None], audio * audio_keep[:, :, None]

    @jaxtyped(typechecker=beartype)
    def flow_loss(
        self,
        video: Float[Tensor, "batch time patch video_feature"],
        audio: Float[Tensor, "batch audio_time audio_feature"],
        actions: Float[Tensor, "batch time control"],
        action_present: Int[Tensor, "batch"],  # noqa: F821
    ) -> dict[str, Tensor]:
        if self.training and self.action_dropout > 0:
            keep = torch.rand(action_present.shape[0], device=video.device) >= self.action_dropout
            action_present = action_present * keep
        conditioned = self.encode_actions(actions, action_present)
        terms = flow_matching_terms(
            self.transport,
            self.predictor,
            video,
            audio,
            self.context_steps,
            conditioned[:, self.context_steps :],
            conditioned[:, : self.context_steps],
            self.video_weight,
            self.audio_weight,
            self.audio_mask,
            self.video_step_weights,
        )
        outputs = {
            "loss": terms.loss,
            "video_flow_loss": terms.video_loss.detach(),
            "audio_flow_loss": terms.audio_loss.detach(),
            **self.routing_metrics(),
        }
        if isinstance(self.predictor, MixtureOfStatesPredictor) and self.predictor.last_router_z is not None:
            router_z = self.predictor.last_router_z
            outputs = {
                **outputs,
                "loss": outputs["loss"] + self.predictor.settings.z_loss * router_z,
                "routing_z": router_z.detach(),
            }
        if self.mirror_margin.weight > 0:
            margin = self.mirror_margin_loss(video, terms, actions, action_present)
            outputs = {
                **outputs,
                "loss": outputs["loss"] + self.mirror_margin.weight * margin,
                "mirror_margin_loss": margin.detach(),
            }
        if self.inverse_dynamics is None or self.inverse_dynamics_config.weight <= 0:
            return outputs
        identified = self.inverse_dynamics_terms(
            video, terms.clean_video, terms.interpolant.time, actions, action_present
        )
        weight = self.inverse_dynamics_config.weight
        return {
            **outputs,
            "loss": outputs["loss"] + weight * (identified["real"] + identified["predicted"]),
            "inverse_dynamics_real_loss": identified["real"].detach(),
            "inverse_dynamics_predicted_loss": identified["predicted"].detach(),
        }

    def forward(self, video: Tensor, audio: Tensor, actions: Tensor, action_present: Tensor) -> dict[str, Tensor]:
        video, audio = self.drop_context(*self.silence(video, self.prepare_audio(audio)))
        if self.slim_lsd_weight <= 0 or self.diagonal_fraction >= 1.0:
            return self.flow_loss(video, audio, actions, action_present)
        batch = video.shape[0]
        diagonal = min(batch, int(self.diagonal_fraction * batch + float(torch.rand(()))))
        outputs = {"loss": video.new_zeros((), dtype=torch.float32)}
        if diagonal > 0:
            flow = self.flow_loss(video[:diagonal], audio[:diagonal], actions[:diagonal], action_present[:diagonal])
            outputs = {**flow, "loss": flow["loss"] * diagonal / batch}
        if diagonal == batch:
            return outputs
        conditioned = self.encode_actions(actions[diagonal:], action_present[diagonal:])
        distillation, residual = slim_lsd_loss(
            self.transport,
            self.predictor,
            video[diagonal:],
            audio[diagonal:],
            self.context_steps,
            conditioned[:, self.context_steps :],
            conditioned[:, : self.context_steps],
            self.slim_lsd.maximum_gap,
            self.slim_lsd.maximum_end_time,
            self.slim_lsd.adaptive_power,
        )
        return {
            **outputs,
            "loss": outputs["loss"] + self.slim_lsd_weight * distillation * (batch - diagonal) / batch,
            "slim_lsd_loss": residual,
        }


def build_objective(
    encoder: FrozenEncoderConfig,
    total_frames: int,
    model: WorldModelConfig,
    objective: ObjectiveConfig,
    normalizer: AudioVisualNormalizer,
    device: torch.device,
) -> WorldModelObjective:
    audio_layout = AudioTokenConfig(
        channels=encoder.audio_channels,
        frames_per_step=encoder.audio_tokens_per_step,
        parts=encoder.audio_token_parts,
    )
    pooled = objective.audio_step_pooling
    audio_tokens = audio_layout.model_copy(update={"frames_per_step": 1}) if pooled else audio_layout
    audio_dimension = encoder.audio_latent_dimension // (encoder.audio_tokens_per_step if pooled else 1)
    predictor_class = AudioVisualFlowPredictor if model.mixture_of_states is None else MixtureOfStatesPredictor
    predictor = predictor_class(encoder.video_latent_dimension, audio_dimension, audio_tokens, model)
    patches = encoder.video_patches
    target_steps = (total_frames - encoder.context_frames) // encoder.video_frames_per_step
    data_dimension = target_steps * (patches * encoder.video_latent_dimension + audio_dimension)
    transport = TransportConfig(
        time_distribution=TimeDistributionConfig(shift=objective.time_shift or math.sqrt(data_dimension / 4096)),
        context_noise=objective.context_noise,
    )
    layout = ControlLayout()
    control_encoder = RecordedControlEncoder(
        ControlEncoderConfig(
            layout=layout,
            axis_scales=(1.0,) * len(layout.axis_names),
            hidden_dimension=128,
        ),
        predictor.null_action.shape[0],
    )
    world_model = WorldModelObjective(
        predictor,
        AudioVisualFlowTransport(transport),
        encoder.context_frames // encoder.video_frames_per_step,
        control_encoder,
        normalizer,
        objective.mode,
        objective.slim_lsd,
        audio_layout,
        objective.audio_step_pooling,
        objective.spatial_audio_target,
    ).to(device=device, dtype=torch.float32)
    world_model.action_dropout = objective.action_dropout
    world_model.modality_dropout = objective.modality_dropout
    world_model.audio_history_steps = encoder.kept_audio_history_steps
    world_model.mirror_margin = objective.mirror_margin
    late = torch.arange(target_steps) >= objective.late_target.start
    world_model.video_step_weights = torch.where(late, objective.late_target.weight, 1.0).to(device)
    if objective.inverse_dynamics.weight > 0:
        world_model.attach_inverse_dynamics(objective.inverse_dynamics, encoder.video_latent_dimension, patches)
        world_model.inverse_dynamics.to(device=device, dtype=torch.float32)
    return world_model


def checkpoint_weights(checkpoint: Path, use_ema: bool) -> dict[str, Tensor]:
    if not use_ema:
        return load_file(checkpoint / "model.safetensors")
    averaged = torch.load(checkpoint / "ema.pt", map_location="cpu", weights_only=False)
    return {name.removeprefix("module."): tensor for name, tensor in averaged.items() if name != "n_averaged"}


def restore_objective(
    config: PretrainConfig, encoder: FrozenEncoderConfig, weights: dict[str, Tensor], device: torch.device
) -> WorldModelObjective:
    video, audio = encoder.video_latent_dimension, encoder.audio_latent_dimension
    normalizer = AudioVisualNormalizer(torch.zeros(video), torch.ones(video), torch.zeros(audio), torch.ones(audio))
    objective = build_objective(
        encoder, config.encoder.total_frames, config.model, config.objective, normalizer, device
    )
    objective.load_state_dict(weights)
    return objective.eval()
