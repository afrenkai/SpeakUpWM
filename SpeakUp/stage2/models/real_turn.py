from math import radians, tan
from typing import TYPE_CHECKING
import torch
from beartype import beartype
from einops import rearrange, reduce
from jaxtyping import Float, jaxtyped
from torch import Tensor, nn
from torch.nn import functional

if TYPE_CHECKING:
    from SpeakUp.models.encoders import JointEncoder


@torch.no_grad()
def encode_audio_modes(
    audio: Tensor, encoder: "JointEncoder", normalizers: nn.ModuleDict, device: torch.device
) -> Tensor:
    config = encoder.config
    active_samples = audio.shape[-1]
    step_samples = config.sample_rate // config.video_rate
    if not step_samples <= active_samples <= config.context_frames * step_samples or active_samples % step_samples:
        raise ValueError("Audio must cover complete model steps within the observed context.")
    stereo = audio[:, :2]
    mono = stereo.mean(dim=-2, keepdim=True).expand_as(stereo)
    variants = torch.stack((stereo, mono, torch.zeros_like(stereo), stereo.flip(-2)), dim=1)
    conditions = rearrange(variants, "batch mode ear sample -> (batch mode) ear sample").to(device)
    normalized = normalizers.audio(encoder.encode_stereo_context(conditions).float())
    return reduce(
        normalized,
        "(b mode) time (channel phase feature) -> b mode (channel feature)",
        "mean",
        b=len(audio),
        phase=config.audio_tokens_per_step,
        channel=config.audio_channels,
    )


class TurnForecast(nn.Module):

    def __init__(self, features: int, grid: tuple[int, int], field_of_view: float, width: int) -> None:
        super().__init__()
        self.grid = grid
        self.extent = tan(radians(field_of_view) / 2)
        height, columns = grid
        rows, cols = torch.meshgrid(
            (torch.arange(height) + 0.5) * 2 / height - 1,
            (torch.arange(columns) + 0.5) * 2 / columns - 1,
            indexing="ij",
        )
        self.register_buffer("rays", torch.stack((cols, rows), dim=-1), persistent=False)
        self.patch = nn.Linear(features, width)
        self.context = nn.Linear(features + 1, width)
        self.residual = nn.Sequential(nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, features))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def warp(self, video: Tensor, actions: Tensor) -> Tensor:
        rays = self.rays.to(video)
        theta = actions.to(rays).deg2rad()[:, None, None]
        lateral = rays[..., 0] * self.extent
        forward = (theta.cos() - theta.sin() * lateral).clamp_min(1e-4)
        x = (theta.cos() * lateral + theta.sin()) / (self.extent * forward)
        y = rays[..., 1] / forward
        sample = torch.stack((x, y), dim=-1)
        grid = rearrange(
            sample[None].expand(len(video), -1, -1, -1, -1), "batch action h w coord -> (batch action) h w coord"
        )
        images = rearrange(video, "batch (h w) feature -> batch feature h w", h=self.grid[0])
        source = rearrange(
            images[:, None].expand(-1, len(actions), -1, -1, -1),
            "batch action feature h w -> (batch action) feature h w",
        )
        warped = functional.grid_sample(source, grid, padding_mode="border", align_corners=False)
        return rearrange(warped, "(batch action) feature h w -> batch action (h w) feature", action=len(actions))

    @jaxtyped(typechecker=beartype)
    def forward(
        self, video: Float[Tensor, "batch patch feature"], actions: Float[Tensor, "action"]  # noqa: F821
    ) -> Float[Tensor, "batch action patch feature"]:
        rotated = self.warp(video, actions)
        opening = video.mean(dim=1)[:, None].expand(-1, len(actions), -1)
        control = (actions / 90)[None, :, None].expand(len(video), -1, -1)
        context = self.context(torch.cat((opening, control), dim=-1))
        return rotated + self.residual(self.patch(rotated) + context[:, :, None])


class SteeringHead(nn.Module):
    def __init__(self, video_width: int, audio_width: int, width: int) -> None:
        super().__init__()
        self.video = nn.Sequential(nn.LayerNorm(video_width), nn.Linear(video_width, width), nn.GELU())
        self.audio = nn.Sequential(nn.LayerNorm(audio_width), nn.Linear(audio_width, width), nn.GELU())
        self.policy = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Dropout(0.1), nn.Linear(width, 3))

    def forward(self, video: Tensor, audio: Tensor) -> Tensor:
        return self.policy(torch.cat((self.video(video), self.audio(audio)), dim=-1))


class ViewRanker(nn.Module):
    def __init__(self, video_dimension: int, audio_dimension: int, width: int) -> None:
        super().__init__()
        self.visual = nn.Sequential(nn.LayerNorm(video_dimension), nn.Linear(video_dimension, width), nn.GELU())
        self.audio = nn.Sequential(nn.LayerNorm(audio_dimension), nn.Linear(audio_dimension, width), nn.GELU())
        self.score = nn.Sequential(nn.Linear(6 * width + 1, width), nn.GELU(), nn.Dropout(0.1), nn.Linear(width, 1))

    def forward(self, opening: Tensor, candidate: Tensor, audio: Tensor, commands: Tensor) -> Tensor:
        opening = self.visual(opening)[:, None]
        ears = self.audio(audio)[:, None]
        shared = torch.cat((opening, ears), dim=-1).expand(-1, len(commands), -1)
        visual = rearrange(self.visual(candidate), "batch action patch feature -> batch action (patch feature)")
        action = (commands / 90)[None, :, None].expand(len(shared), -1, -1)
        return self.score(torch.cat((shared, visual, action), dim=-1)).squeeze(-1)
