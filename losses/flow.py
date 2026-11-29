import torch
from beartype import beartype
from einops import rearrange, reduce
from jaxtyping import Float, jaxtyped
from torch import Tensor
from losses.loss_types import FlowTerms
from models.predictor_types import FlowPredictor
from transport.flow import AudioVisualFlowTransport


@jaxtyped(typechecker=beartype)
def flow_matching_terms(
    transport: AudioVisualFlowTransport,
    predictor: FlowPredictor,
    video_latents: Float[Tensor, "batch time patch video_feature"],
    audio_latents: Float[Tensor, "batch audio_time audio_feature"],
    context_steps: int,
    actions: Float[Tensor, "batch target_time action"],
    context_actions: Float[Tensor, "batch context_time action"],
    video_weight: float,
    audio_weight: float,
    audio_mask: Float[Tensor, "audio_feature"],  # noqa: F821
    video_step_weights: Float[Tensor, "target_time"],  # noqa: F821
) -> FlowTerms:
    assert 0 < context_steps < video_latents.shape[1]
    context_video = video_latents[:, :context_steps].detach()
    audio_context_steps = context_steps + audio_latents.shape[1] - video_latents.shape[1]
    context_audio = audio_latents[:, :audio_context_steps].detach()
    target_video = transport.video_target(video_latents[:, context_steps:].detach(), context_video)
    interpolant = transport.sample_interpolant(target_video, audio_latents[:, audio_context_steps:].detach())
    context_noise = None
    if transport.config.context_noise > 0:
        context_noise = transport.config.context_noise * torch.rand(
            context_video.shape[0], device=context_video.device, dtype=context_video.dtype
        )
        video_level = rearrange(context_noise, "batch -> batch 1 1 1")
        audio_level = rearrange(context_noise, "batch -> batch 1 1")
        context_video = (1.0 - video_level) * context_video + video_level * torch.randn_like(context_video)
        context_audio = (1.0 - audio_level) * context_audio + audio_level * torch.randn_like(context_audio)
    video_velocity, audio_velocity = predictor(
        interpolant.video_state,
        interpolant.audio_state,
        interpolant.time,
        interpolant.time,
        context_video,
        context_audio,
        actions,
        context_actions=context_actions,
        context_noise=context_noise,
    )
    video_error = (video_velocity.float() - interpolant.video_velocity.float()).square()
    step_error = reduce(video_error, "batch time patch feature -> time", "mean")
    video_loss = (step_error * video_step_weights).sum() / video_step_weights.sum()
    audio_error = (audio_velocity.float() - interpolant.audio_velocity.float()).square()
    audio_loss = (audio_error * audio_mask).mean() / audio_mask.mean()
    loss = video_weight * video_loss + audio_weight * audio_loss
    assert loss.dtype == torch.float32
    remaining = rearrange(1.0 - interpolant.time, "batch -> batch 1 1 1")
    clean_video = transport.video_frames(
        interpolant.video_state + remaining * video_velocity, video_latents[:, :context_steps].detach()
    )
    return FlowTerms(
        loss=loss,
        video_loss=video_loss,
        audio_loss=audio_loss,
        clean_video=clean_video,
        interpolant=interpolant,
        context_video=context_video,
        context_audio=context_audio,
        context_noise=context_noise,
    )


@jaxtyped(typechecker=beartype)
def alternate_clean_video(
    transport: AudioVisualFlowTransport,
    predictor: FlowPredictor,
    terms: FlowTerms,
    rows: int,
    reference_video: Float[Tensor, "rows context_time patch video_feature"],
    actions: Float[Tensor, "rows target_time action"],
    context_actions: Float[Tensor, "rows context_time action"],
) -> Float[Tensor, "rows target_time patch video_feature"]:
    interpolant = terms.interpolant
    velocities = predictor(
        interpolant.video_state[:rows],
        interpolant.audio_state[:rows],
        interpolant.time[:rows],
        interpolant.time[:rows],
        terms.context_video[:rows],
        terms.context_audio[:rows],
        actions,
        context_actions=context_actions,
        context_noise=None if terms.context_noise is None else terms.context_noise[:rows],
    )
    remaining = rearrange(1.0 - interpolant.time[:rows], "batch -> batch 1 1 1")
    return transport.video_frames(interpolant.video_state[:rows] + remaining * velocities[0], reference_video)
