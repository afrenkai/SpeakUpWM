from math import ceil, isqrt
from pathlib import Path
from typing import TYPE_CHECKING, Self
import torch
from beartype import beartype
from einops import rearrange, reduce
from huggingface_hub.constants import HF_HUB_OFFLINE
from jaxtyping import Float, UInt8, jaxtyped
from torch import Tensor, nn
from torch.nn import functional
from torchvision.transforms.functional import normalize
from Demo.backend.schema import ForecastMode, ForecastOptions
from SpeakUp.stage2.models.spatial import resize_grid

if TYPE_CHECKING:
    from SpeakUp.models.speakup import SpeakUp


class VJepa:
    """Video-only predictor that groups consecutive frames into tubelets."""

    def __init__(self, encoder: nn.Module, predictor: nn.Module) -> None:
        """Use the same patch and tubelet layout for both models."""
        self.encoder = encoder
        self.predictor = predictor

    @classmethod
    def from_hub(cls, device: torch.device | str, total_frames: int, context_frames: int) -> Self:
        """
        Load V-JEPA with separate tubelets for the observed and predicted frames.

        Raises:
            FileNotFoundError: If offline mode is enabled and the weights are missing from the
                cache.
        """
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
        """Predict future patch features, repeating the last frame to fill a partial tubelet."""
        tubelet = self.predictor.tubelet_size
        # With two-frame tubelets, five frames become (0, 1), (2, 3), (4, 4) after clamping.
        indices = torch.arange(ceil(frames.shape[1] / tubelet) * tubelet, device=frames.device)
        pixels = frames[0, indices.clamp_max(frames.shape[1] - 1)].float() / 255
        size = (self.predictor.img_height, self.predictor.img_width)
        pixels = functional.interpolate(pixels, size, mode="bilinear", align_corners=False, antialias=True)
        pixels = normalize(pixels, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        context = self.encoder(rearrange(pixels, "time channel height width -> 1 channel time height width"))
        patches = self.predictor.grid_height * self.predictor.grid_width
        visible = torch.arange(context.shape[1], device=frames.device)[None]
        # The predictor numbers patches continuously, so future token IDs start after the visible grid.
        targets = torch.arange(ceil(steps / tubelet) * patches, device=frames.device)[None] + context.shape[1]
        forecast, reference = self.predictor(context, masks_x=visible, masks_y=targets)
        return (
            rearrange(reference.float(), "1 (time patch) feature -> time patch feature", patch=patches),
            rearrange(forecast.float(), "1 (time patch) feature -> time patch feature", patch=patches),
        )


def comparison_views(
    context: Tensor,
    stereo: Tensor,
    muted: Tensor,
    reference: Tensor,
    forecast: Tensor,
    tubelet: int,
) -> dict[str, Tensor]:
    """
    Map all three forecasts to colors fitted on the observed SpeakUp features.

    @param: context - Observed patch features used to fit the palette. (Tensor)
    @param: stereo - Forecast with stereo sound. (Tensor)
    @param: muted - Forecast with sound masked. (Tensor)
    @param: reference - Observed video-only features grouped by tubelet. (Tensor)
    @param: forecast - Predicted video-only features. (Tensor)
    @param: tubelet - Frames per tubelet. (int)

    Returns:
        dict[str, Tensor] - RGB bytes by mode, indexed by frame, patch and color channel.
    """
    flattened = context.flatten(0, 1)
    indices = torch.linspace(0, len(flattened) - 1, min(256, len(flattened)), device=context.device).long()
    sample = flattened[indices]
    center = sample.mean(dim=0)
    basis = torch.linalg.svd(sample - center, full_matrices=False).Vh[:3].T
    observed, stereo_rgb, muted_rgb = ((values - center) @ basis for values in (context, stereo, muted))
    low, high = torch.quantile(observed.flatten(0, 1), observed.new_tensor([0.02, 0.98]), dim=0).unbind()

    indices = torch.arange(len(reference) * tubelet, device=context.device).clamp_max(len(context) - 1)
    # Match the V-JEPA time grid by averaging SpeakUp colors over each observed tubelet.
    grouped = reduce(observed[indices], "(time frame) patch color -> time patch color", "mean", frame=tubelet)
    targets = resize_grid(grouped, isqrt(reference.shape[1]), "bilinear").flatten(0, 1)
    samples = reference.flatten(0, 1)
    origin = samples.mean(dim=0)
    targets_mean = targets.mean(dim=0)
    samples = samples - origin
    # Fit a regularized color map on observed patches only. The two models use different feature bases.
    penalties = torch.eye(samples.shape[-1], device=samples.device) * 64
    coefficients = torch.linalg.solve(samples.T @ samples + penalties, samples.T @ (targets - targets_mean))
    # Repeat each predicted color for its whole tubelet, then trim the partial last group.
    vjepa_rgb = ((forecast - origin) @ coefficients + targets_mean).repeat_interleave(tubelet, dim=0)[: len(stereo)]

    spread = (high - low).clamp_min(torch.finfo(observed.dtype).eps)
    return {
        f"{mode}_rgb": (((colors - low) / spread).clamp(0, 1) * 255).round().to(torch.uint8)
        for mode, colors in (
            (ForecastMode.stereo, stereo_rgb),
            (ForecastMode.muted, muted_rgb),
            (ForecastMode.vjepa, vjepa_rgb),
        )
    }


@torch.inference_mode()
def forecast_artifact(
    model: "SpeakUp",
    frames: Tensor,
    waveform: Tensor,
    options: ForecastOptions,
    baseline: VJepa | None,
) -> dict[str, Tensor]:
    """
    Run the stereo forecast and reuse its seed for the optional muted comparison.

    @param: model - Model used for the stereo and muted forecasts. (SpeakUp)
    @param: frames - Observed RGB frames. (Tensor)
    @param: waveform - Audio aligned with the opening. (Tensor)
    @param: options - Solver settings and random seed. (ForecastOptions)
    @param: baseline - Video-only predictor, or None for stereo alone. (VJepa | None)

    Returns:
        dict[str, Tensor] - Always includes predicted_video and predicted_audio. Comparison runs also
        include muted_video, muted_audio, vjepa_video and the three RGB previews.
    """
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
        ),
    }
