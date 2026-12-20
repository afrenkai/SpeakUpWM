from math import ceil, isqrt
from pathlib import Path
from typing import TYPE_CHECKING, Self
import torch
from beartype import beartype
from einops import rearrange, reduce
from huggingface_hub.constants import HF_HUB_OFFLINE
from jaxtyping import Float, Float32, UInt8, jaxtyped
from torch import Tensor, nn
from torch.nn import functional
from torchvision.transforms.functional import normalize
from Demo.backend.schema import CameraSettings, ForecastMode, ForecastOptions
from SpeakUp.stage2.models.spatial import resize_grid, yaw_views

if TYPE_CHECKING:
    from SpeakUp.models.speakup import SpeakUp


class VJepa:
    def __init__(self, encoder: nn.Module, predictor: nn.Module) -> None:
        self.encoder = encoder
        self.predictor = predictor

    @classmethod
    def from_hub(cls, device: torch.device | str, total_frames: int, context_frames: int) -> Self:
        length = 2 * (ceil(context_frames / 2) + ceil((total_frames - context_frames) / 2))
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / "vjepa2_1_vitb_dist_vitG_384.pt"
        if HF_HUB_OFFLINE and not checkpoint.is_file():
            raise FileNotFoundError("Run warm_cache before serving V-JEPA offline.")
        encoder, predictor = torch.hub.load(
            "/opt/vjepa2",
            "vjepa2_1_vit_base_384",
            source="local",
            num_frames=max(64, length),
        )
        return cls(encoder.to(device).eval(), predictor.to(device).eval())

    @jaxtyped(typechecker=beartype)
    def forecast(
        self, frames: UInt8[Tensor, "1 context 3 height width"], steps: int
    ) -> tuple[Float[Tensor, "observed patch feature"], Float[Tensor, "future patch feature"]]:
        tubelet = self.predictor.tubelet_size
        indices = torch.arange(ceil(frames.shape[1] / tubelet) * tubelet, device=frames.device)
        pixels = frames[0, indices.clamp_max(frames.shape[1] - 1)].float() / 255
        size = (self.predictor.img_height, self.predictor.img_width)
        pixels = functional.interpolate(pixels, size, mode="bilinear", align_corners=False, antialias=True)
        pixels = normalize(pixels, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        context = self.encoder(rearrange(pixels, "time channel height width -> 1 channel time height width"))
        patches = self.predictor.grid_height * self.predictor.grid_width
        visible = torch.arange(context.shape[1], device=frames.device)[None]
        targets = torch.arange(ceil(steps / tubelet) * patches, device=frames.device)[None] + context.shape[1]
        forecast, reference = self.predictor(context, masks_x=visible, masks_y=targets)
        return (
            rearrange(reference.float(), "1 (time patch) feature -> time patch feature", patch=patches),
            rearrange(forecast.float(), "1 (time patch) feature -> time patch feature", patch=patches),
        )


@jaxtyped(typechecker=beartype)
def visual_action(
    opening: Float32[Tensor, "patch feature"],
    future: Float32[Tensor, "step patch feature"],
    rate: float,
) -> int:
    settings = CameraSettings()
    index = min(max(0, round(settings.forecast_seconds * rate) - 1), len(future) - 1)
    target = future[index]
    grid = isqrt(len(opening))
    angles = opening.new_tensor(settings.action_degrees)
    interior = opening.new_zeros((grid, grid))
    interior[1:-1, 1:-1] = 1
    patches = torch.cat((opening, interior.reshape(-1, 1)), dim=-1)
    views = yaw_views(patches, angles, settings.field_of_view_degrees)
    overlap = views[..., -1] > 0.999
    gain = functional.cosine_similarity(views[..., :-1], target[None], dim=-1) - functional.cosine_similarity(
        opening, target, dim=-1
    )
    scores = (gain * overlap).sum(dim=-1) / overlap.sum(dim=-1).clamp_min(1)
    hold = settings.action_degrees.index(0.0)
    best = int(scores.argmax()) if scores.max() > scores[hold] else hold
    return int(angles[best].sign().item())


def comparison_views(
    context: Tensor,
    stereo: Tensor,
    muted: Tensor,
    reference: Tensor,
    forecast: Tensor,
    tubelet: int,
    rate: int,
) -> dict[str, Tensor]:
    flattened = context.flatten(0, 1)
    indices = torch.linspace(0, len(flattened) - 1, min(256, len(flattened)), device=context.device).long()
    sample = flattened[indices]
    center = sample.mean(dim=0)
    basis = torch.linalg.svd(sample - center, full_matrices=False).Vh[:3].T
    observed, stereo_rgb, muted_rgb = ((values - center) @ basis for values in (context, stereo, muted))
    low, high = torch.quantile(observed.flatten(0, 1), observed.new_tensor([0.02, 0.98]), dim=0).unbind()

    indices = torch.arange(len(reference) * tubelet, device=context.device).clamp_max(len(context) - 1)
    grouped = reduce(observed[indices], "(time frame) patch color -> time patch color", "mean", frame=tubelet)
    targets = resize_grid(grouped, isqrt(reference.shape[1]), "bilinear").flatten(0, 1)
    samples = reference.flatten(0, 1)
    origin = samples.mean(dim=0)
    targets_mean = targets.mean(dim=0)
    samples = samples - origin
    penalties = torch.eye(samples.shape[-1], device=samples.device) * 64
    coefficients = torch.linalg.solve(samples.T @ samples + penalties, samples.T @ (targets - targets_mean))
    vjepa_rgb = ((forecast - origin) @ coefficients + targets_mean).repeat_interleave(tubelet, dim=0)[: len(stereo)]

    comparison = {}
    for mode, colors, opening, future, video_rate in (
        (ForecastMode.stereo, stereo_rgb, context[-1], stereo, float(rate)),
        (ForecastMode.muted, muted_rgb, context[-1], muted, float(rate)),
        (ForecastMode.vjepa, vjepa_rgb, reference[-1], forecast, rate / tubelet),
    ):
        spread = (high - low).clamp_min(torch.finfo(colors.dtype).eps)
        comparison[f"{mode}_rgb"] = (((colors - low) / spread).clamp(0, 1) * 255).round().to(torch.uint8)
        comparison[f"{mode}_action"] = torch.tensor(visual_action(opening, future, video_rate))
    return comparison


@torch.inference_mode()
def forecast_artifact(
    model: "SpeakUp",
    frames: Tensor,
    waveform: Tensor,
    options: ForecastOptions,
    baseline: VJepa | None,
) -> dict[str, Tensor]:
    config = model.encoder_config
    context, sound = model.encode(frames, waveform)
    context, sound = (
        context[:, : config.context_frames],
        sound[:, : config.context_frames],
    )
    muted_sound = torch.zeros_like(sound)
    with torch.autocast(frames.device.type, dtype=torch.bfloat16, enabled=frames.is_cuda):
        stereo, audio = model.generate(
            context,
            sound,
            steps=options.steps,
            seed=options.seed,
        )
        if baseline is None:
            return {"predicted_video": stereo.float(), "predicted_audio": audio.float()}
        muted, muted_audio = model.generate(
            context,
            muted_sound,
            steps=options.steps,
            seed=options.seed,
        )
        reference, prediction = baseline.forecast(frames, stereo.shape[2])
    return {
        "predicted_video": stereo.half(),
        "predicted_audio": audio.float(),
        "muted_video": muted.half(),
        "muted_audio": muted_audio.float(),
        "vjepa_video": prediction.half(),
        **comparison_views(
            context[0].float(),
            stereo[0, 0].float(),
            muted[0, 0].float(),
            reference,
            prediction,
            baseline.predictor.tubelet_size,
            config.video_rate,
        ),
    }
