from math import ceil, isqrt
from typing import TYPE_CHECKING, Self
import torch
from beartype import beartype
from einops import rearrange
from jaxtyping import Float, Float32, UInt8, jaxtyped
from torch import Tensor, nn
from torch.nn import functional
from torchvision.transforms.functional import normalize
from backend.schema import ForecastMode, ForecastOptions, TurnBundle
from stage2.models.real_turn import TurnForecast
from stage2.models.transition import InspectionPolicy

if TYPE_CHECKING:
    from utils.hub import SpeakUpModel


class VJepa:
    def __init__(self, encoder: nn.Module, predictor: nn.Module) -> None:
        self.encoder = encoder
        self.predictor = predictor

    @classmethod
    def from_hub(
        cls, device: torch.device, total_frames: int, context_frames: int
    ) -> Self:
        length = 2 * (
            ceil(context_frames / 2) + ceil((total_frames - context_frames) / 2)
        )
        encoder, predictor = torch.hub.load(
            "/opt/vjepa2",
            "vjepa2_1_vit_base_384",
            source="local",
            pretrained=False,
            num_frames=max(64, length),
        )
        weights = torch.hub.load_state_dict_from_url(
            "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt",
            map_location="cpu",
            weights_only=True,
        )
        for module, key in ((encoder, "ema_encoder"), (predictor, "predictor")):
            module.load_state_dict(
                {
                    name.removeprefix("module.").removeprefix("backbone."): value
                    for name, value in weights[key].items()
                }
            )
        return cls(encoder.to(device).eval(), predictor.to(device).eval())

    @jaxtyped(typechecker=beartype)
    def forecast(
        self, frames: UInt8[Tensor, "1 context 3 height width"], steps: int
    ) -> tuple[
        Float[Tensor, "observed patch feature"], Float[Tensor, "future patch feature"]
    ]:
        tubelet = self.predictor.tubelet_size
        indices = torch.arange(
            ceil(frames.shape[1] / tubelet) * tubelet, device=frames.device
        )
        pixels = frames[0, indices.clamp_max(frames.shape[1] - 1)].float() / 255
        size = (self.predictor.img_height, self.predictor.img_width)
        pixels = functional.interpolate(
            pixels, size, mode="bilinear", align_corners=False, antialias=True
        )
        pixels = normalize(pixels, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        context = self.encoder(
            rearrange(
                pixels, "time channel height width -> 1 channel time height width"
            )
        )
        patches = self.predictor.grid_height * self.predictor.grid_width
        visible = torch.arange(context.shape[1], device=frames.device)[None]
        targets = (
            torch.arange(ceil(steps / tubelet) * patches, device=frames.device)[None]
            + context.shape[1]
        )
        forecast, reference = self.predictor(context, masks_x=visible, masks_y=targets)
        return (
            rearrange(
                reference.float(),
                "1 (time patch) feature -> time patch feature",
                patch=patches,
            ),
            rearrange(
                forecast.float(),
                "1 (time patch) feature -> time patch feature",
                patch=patches,
            ),
        )


@jaxtyped(typechecker=beartype)
def visual_action(
    opening: Float32[Tensor, "patch feature"],
    future: Float32[Tensor, "step patch feature"],
    rate: float,
) -> int:
    settings = TurnBundle()
    index = min(max(0, round(settings.forecast_seconds * rate) - 1), len(future) - 1)
    target = future[index]
    grid = isqrt(len(opening))
    angles = opening.new_tensor(settings.action_degrees)
    geometry = TurnForecast(
        opening.shape[-1],
        (grid, grid),
        settings.field_of_view_degrees,
        settings.head_width,
    )
    geometry = geometry.to(opening.device)
    interior = opening.new_zeros((grid, grid))
    interior[1:-1, 1:-1] = 1
    patches = torch.cat((opening, interior.reshape(-1, 1)), dim=-1)[None]
    views = geometry.warp(patches, angles)[0]
    overlap = views[..., -1] > 0.999
    # Compare each turn to hold over the same visible patches.
    gain = functional.cosine_similarity(
        views[..., :-1], target[None], dim=-1
    ) - functional.cosine_similarity(opening, target, dim=-1)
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
    speakup_actions: tuple[int | None, int | None] = (None, None),
) -> dict[str, Tensor]:
    flattened = context.flatten(0, 1)
    indices = torch.linspace(
        0, len(flattened) - 1, min(256, len(flattened)), device=context.device
    ).long()
    sample = flattened[indices]
    center = sample.mean(dim=0)
    basis = torch.linalg.svd(sample - center, full_matrices=False).Vh[:3].T
    observed, stereo_rgb, muted_rgb = (
        (values - center) @ basis for values in (context, stereo, muted)
    )
    low, high = torch.quantile(
        observed.flatten(0, 1), observed.new_tensor([0.02, 0.98]), dim=0
    ).unbind()

    # Align V-JEPA colors using corresponding observed patches. Never use future frames for this fit.
    grouped = torch.arange(len(reference) * tubelet, device=context.device).clamp_max(
        len(context) - 1
    )
    grouped = (
        observed[grouped]
        .reshape(len(reference), tubelet, *observed.shape[1:])
        .mean(dim=1)
    )
    target_grid = isqrt(reference.shape[1])
    aligned = functional.interpolate(
        rearrange(
            grouped,
            "time (height width) color -> time color height width",
            height=isqrt(context.shape[1]),
        ),
        (target_grid, target_grid),
        mode="bilinear",
        align_corners=False,
    )
    targets = rearrange(aligned, "time color height width -> (time height width) color")
    samples = reference.flatten(0, 1)
    origin = samples.mean(dim=0)
    targets_mean = targets.mean(dim=0)
    samples = samples - origin
    penalties = torch.eye(samples.shape[-1], device=samples.device) * 64
    coefficients = torch.linalg.solve(
        samples.T @ samples + penalties, samples.T @ (targets - targets_mean)
    )
    vjepa_rgb = ((forecast - origin) @ coefficients + targets_mean).repeat_interleave(
        tubelet, dim=0
    )[: len(stereo)]

    comparison = {}
    for mode, colors, opening, future, video_rate, action in (
        (
            ForecastMode.stereo,
            stereo_rgb,
            context[-1],
            stereo,
            float(rate),
            speakup_actions[0],
        ),
        (
            ForecastMode.muted,
            muted_rgb,
            context[-1],
            muted,
            float(rate),
            speakup_actions[1],
        ),
        (ForecastMode.vjepa, vjepa_rgb, reference[-1], forecast, rate / tubelet, None),
    ):
        spread = (high - low).clamp_min(torch.finfo(colors.dtype).eps)
        comparison[f"{mode}_rgb"] = (
            (((colors - low) / spread).clamp(0, 1) * 255).round().to(torch.uint8)
        )
        comparison[f"{mode}_action"] = torch.tensor(
            visual_action(opening, future, video_rate) if action is None else action
        )
    return comparison


@torch.inference_mode()
def forecast_artifact(
    model: "SpeakUpModel",
    frames: Tensor,
    waveform: Tensor,
    options: ForecastOptions,
    baseline: VJepa | None,
    policy: InspectionPolicy | None = None,
) -> dict[str, Tensor]:
    config = model.encoder_config
    context, sound = model.encode(frames, waveform)
    context, sound = (
        context[:, : config.context_frames],
        sound[:, : config.context_frames],
    )
    muted_sound = torch.zeros_like(sound)
    horizon = config.total_frames - config.context_frames
    samples = config.context_frames * (config.sample_rate // config.video_rate)
    stereo_waveform = waveform[:, :2, :samples]
    stereo_controls, stereo_action = (
        policy.choose(context, sound, horizon, stereo_waveform)
        if policy is not None
        else (None, None)
    )
    muted_controls, muted_action = (
        policy.choose(context, muted_sound, horizon, torch.zeros_like(stereo_waveform))
        if policy is not None and baseline is not None
        else (None, None)
    )
    with torch.autocast(
        frames.device.type, dtype=torch.bfloat16, enabled=frames.is_cuda
    ):
        stereo, audio = model.generate(
            context,
            sound,
            steps=options.steps,
            seed=options.seed,
            target_controls=stereo_controls,
        )
        if baseline is None:
            return {"predicted_video": stereo.float(), "predicted_audio": audio.float()}
        muted, muted_audio = model.generate(
            context,
            muted_sound,
            steps=options.steps,
            seed=options.seed,
            target_controls=muted_controls,
        )
        reference, prediction = baseline.forecast(frames, stereo.shape[2])
    return {
        "predicted_video": stereo.half(),
        "predicted_audio": audio.float(),
        "muted_video": muted.half(),
        "muted_audio": muted_audio.float(),
        "vjepa_video": prediction.half(),
        **(
            {"stereo_controls": stereo_controls, "muted_controls": muted_controls}
            if stereo_controls is not None and muted_controls is not None
            else {}
        ),
        **comparison_views(
            context[0].float(),
            stereo[0, 0].float(),
            muted[0, 0].float(),
            reference,
            prediction,
            baseline.predictor.tubelet_size,
            config.video_rate,
            (stereo_action, muted_action),
        ),
    }
