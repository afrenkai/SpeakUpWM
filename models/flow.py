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
    context_video, context_audio = video[:, :context_steps].detach(), audio[:, :context_steps].detach()
    target_video = video[:, context_steps:].detach() - context_video[:, -1:]
    target_audio = audio[:, context_steps:].detach()
    # pretty standard to make a t_sample() s.t. t ~ logit normal dist between 0 and 1 
    # for beta timestep scheduling
    time = compute_density_for_timestep_sampling("logit_normal", video.shape[0], 0.0, 1.0, device=video.device)
    # offset or shift param taken from fluxv3
    time = time / (shift - (shift - 1.0) * time)
    video_noise, audio_noise = torch.randn_like(target_video), torch.randn_like(target_audio)
    video_time, audio_time = rearrange(time, "b -> b 1 1 1"), rearrange(time, "b -> b 1 1")
    video_state = (1.0 - video_time) * video_noise + video_time * target_video
    audio_state = (1.0 - audio_time) * audio_noise + audio_time * target_audio
    context_noise = None
    if context_noise_level > 0:
        context_noise = context_noise_level * torch.rand(video.shape[0], device=video.device, dtype=video.dtype)
        video_level, audio_level = rearrange(context_noise, "b -> b 1 1 1"), rearrange(context_noise, "b -> b 1 1")
        context_video = (1.0 - video_level) * context_video + video_level * torch.randn_like(context_video)
        context_audio = (1.0 - audio_level) * context_audio + audio_level * torch.randn_like(context_audio)
    video_velocity, audio_velocity = predictor(
        video_state, audio_state, time, context_video, context_audio, context_noise
    )
    video_error = (video_velocity.float() - (target_video - video_noise).float()).square()
    step_error = reduce(video_error, "batch time patch feature -> time", "mean")
    video_loss = step_error.mean()
    audio_error = (audio_velocity.float() - (target_audio - audio_noise).float()).square()
    audio_loss = (audio_error * audio_mask).mean() / audio_mask.mean()
    # L_tot = v + a (no regularization terms)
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
    noise_levels = torch.linspace(1.0, 0.0, steps + 1)[:-1].tolist()
    video_scheduler, audio_scheduler = (FlowMatchEulerDiscreteScheduler(shift=shift) for modality in range(2))
    for scheduler in (video_scheduler, audio_scheduler):
        scheduler.set_timesteps(sigmas=noise_levels, device=video_state.device)
    for index, timestep in enumerate(video_scheduler.timesteps):
        time = (1.0 - video_scheduler.sigmas[index]).expand(video_state.shape[0])
        video_velocity, audio_velocity = predictor(video_state, audio_state, time, context_video, context_audio)
        video_state = video_scheduler.step(-video_velocity.float(), timestep, video_state).prev_sample
        audio_state = audio_scheduler.step(-audio_velocity.float(), timestep, audio_state).prev_sample
    return video_state + context_video[:, -1:], audio_state
