import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.training_utils import compute_density_for_timestep_sampling
from einops import rearrange, reduce
from torch import Tensor
from models.world_model import FlowPredictor


def flow_terms(
    predictor: FlowPredictor,
    video: Tensor,
    audio: Tensor,
    context_steps: int,
    shift: float,
    context_noise_level: float,
    audio_mask: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return total, video, and audio flow losses for normalized clips.

    Video targets measure change from the last context frame. Audio targets
    use the future audio latents directly. The audio mask selects features
    and must have a positive mean.
    """
    context_video, context_audio = video[:, :context_steps].detach(), audio[:, :context_steps].detach()
    target_video = video[:, context_steps:].detach() - context_video[:, -1:]
    target_audio = audio[:, context_steps:].detach()
    # Draw one logit-normal time per clip. Time runs from pure noise to the clean target.
    time = compute_density_for_timestep_sampling("logit_normal", video.shape[0], 0.0, 1.0, device=video.device)
    # A shift greater than one moves training times toward the noisy end.
    time = time / (shift - (shift - 1.0) * time)
    video_noise, audio_noise = torch.randn_like(target_video), torch.randn_like(target_audio)
    video_time, audio_time = rearrange(time, "b -> b 1 1 1"), rearrange(time, "b -> b 1 1")
    video_state = (1.0 - video_time) * video_noise + video_time * target_video
    audio_state = (1.0 - audio_time) * audio_noise + audio_time * target_audio
    context_noise = None
    if context_noise_level > 0:
        # Corrupt both context modalities at the same level. Keep the video reference from before this corruption.
        context_noise = context_noise_level * torch.rand(video.shape[0], device=video.device, dtype=video.dtype)
        video_level, audio_level = rearrange(context_noise, "b -> b 1 1 1"), rearrange(context_noise, "b -> b 1 1")
        context_video = (1.0 - video_level) * context_video + video_level * torch.randn_like(context_video)
        context_audio = (1.0 - audio_level) * context_audio + audio_level * torch.randn_like(context_audio)
    video_velocity, audio_velocity = predictor(
        video_state, audio_state, time, context_video, context_audio, context_noise
    )
    # The straight path from noise to target has constant velocity equal to target minus noise.
    video_error = (video_velocity.float() - (target_video - video_noise).float()).square()
    step_error = reduce(video_error, "batch time patch feature -> time", "mean")
    video_loss = step_error.mean()
    audio_error = (audio_velocity.float() - (target_audio - audio_noise).float()).square()
    # Divide by the selected fraction to average the error over the selected audio features.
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
) -> tuple[Tensor, Tensor]:
    """Integrate the video and audio noise states with Euler steps.

    Use the same schedule for both modalities. Add the last context frame
    to the sampled video deltas to return absolute normalized video latents.
    """
    noise_levels = torch.linspace(1.0, 0.0, steps + 1)[:-1].tolist()
    # Each scheduler owns a step index. Both modalities must advance once per iteration.
    video_scheduler, audio_scheduler = (FlowMatchEulerDiscreteScheduler(shift=shift) for modality in range(2))
    for scheduler in (video_scheduler, audio_scheduler):
        scheduler.set_timesteps(sigmas=noise_levels, device=video_state.device)
    for index, timestep in enumerate(video_scheduler.timesteps):
        # Model time rises from zero to one as scheduler sigma falls.
        # The velocity changes sign because sigma equals one minus model time.
        time = (1.0 - video_scheduler.sigmas[index]).expand(video_state.shape[0])
        video_velocity, audio_velocity = predictor(video_state, audio_state, time, context_video, context_audio)
        video_state = video_scheduler.step(-video_velocity.float(), timestep, video_state).prev_sample
        audio_state = audio_scheduler.step(-audio_velocity.float(), timestep, audio_state).prev_sample
    return video_state + context_video[:, -1:], audio_state
