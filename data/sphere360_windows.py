import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas
import torch
from beartype import beartype
from einops import reduce
from jaxtyping import Float, jaxtyped
from torch import Tensor
from torchcodec.decoders import AudioDecoder, VideoDecoder


@jaxtyped(typechecker=beartype)
def intensity_direction(foa: Float[Tensor, "4 sample"], sample_rate: int) -> dict[str, float]:
    spectrum = torch.stft(foa, n_fft=1024, hop_length=512, window=torch.hann_window(1024), return_complex=True)
    frequencies = torch.fft.rfftfreq(1024, 1 / sample_rate)
    band = spectrum[:, (frequencies > 100) & (frequencies < 8000)]
    omni, left, up, front = band
    axes = torch.stack((front, left, up))
    intensity = (omni.conj()[None] * axes).real.sum(dim=(1, 2))
    energy = ((omni.abs().square() + axes.abs().square().sum(dim=0)) / 2).sum()
    return {
        "audio_azimuth": math.degrees(math.atan2(intensity[1], intensity[0])),
        "audio_elevation": math.degrees(math.atan2(intensity[2], intensity[:2].norm())),
        "audio_diffuseness": float((1 - intensity.norm() / energy.clamp_min(1e-12)).clamp(0.0, 1.0)),
        "audio_energy": float(energy),
        "audio_has_elevation": bool(up.abs().square().sum() > 1e-6 * energy),
    }


@jaxtyped(typechecker=beartype)
def motion_direction(frames: Float[Tensor, "time height width"]) -> dict[str, float]:
    motion = (frames[1:] - frames[:-1]).abs().mean(dim=0)
    grid = reduce(motion, "(row tall) (column wide) -> row column", "mean", row=32, column=64)
    latitude = torch.linspace(90 - 90 / 32, -90 + 90 / 32, 32)
    weighted = grid * torch.cos(torch.deg2rad(latitude))[:, None]
    smoothed = torch.nn.functional.avg_pool2d(
        torch.nn.functional.pad(weighted[None, None], (1, 1, 0, 0), mode="circular"), 3, stride=1, padding=(1, 0)
    )[0, 0]
    peak = int(smoothed.argmax())
    row, column = divmod(peak, 64)
    return {
        "visual_azimuth": (0.5 - (column + 0.5) / 64) * 360,
        "visual_elevation": float(latitude[row]),
        "visual_peak": float(smoothed.max() / smoothed.mean().clamp_min(1e-8)),
    }


def clip_windows(
    root: Path,
    key: str,
    context_seconds: float,
    total_seconds: float,
    stride: float,
    label_seconds: float,
    video_suffix: str,
) -> list[dict[str, object]]:
    try:
        audio = AudioDecoder(str(root / "audio" / f"{key}.webm"), sample_rate=48000)
        video = VideoDecoder(str(root / "video" / f"{key}{video_suffix}"), seek_mode="approximate")
        duration = min(float(audio.metadata.duration_seconds or 0.0), float(video.metadata.duration_seconds or 0.0))
        rows = []
        for start in np.arange(0.0, duration - total_seconds, stride):
            context_end = float(start) + context_seconds
            foa = audio.get_samples_played_in_range(
                start_seconds=context_end - label_seconds, stop_seconds=context_end
            ).data.float()
            timestamps = np.linspace(context_end - label_seconds - 0.2, context_end - 0.05, 7).tolist()
            frames = video.get_frames_played_at(seconds=timestamps).data.float().mean(dim=1) / 255
            height, width = frames.shape[-2] // 32 * 32, frames.shape[-1] // 64 * 64
            rows.append(
                {
                    "media_id": key,
                    "start": float(start),
                    "label": "directional",
                    **intensity_direction(foa, 48000),
                    **motion_direction(frames[:, :height, :width]),
                }
            )
        return rows
    except (RuntimeError, ValueError) as error:
        print(f"skip {key}: {error}", flush=True)
        return []


def main(
    root: Path, output: Path, split: str, context: float, total: float, stride: float, label: float, suffix: str
) -> None:
    keys = [line.strip() for line in (root / "splits" / "sphere360" / f"{split}.txt").read_text().splitlines()]
    keys = [key for key in keys if key]
    with ProcessPoolExecutor(8) as pool:
        clips = list(
            pool.map(
                clip_windows,
                [root] * len(keys),
                keys,
                [context] * len(keys),
                [total] * len(keys),
                [stride] * len(keys),
                [label] * len(keys),
                [suffix] * len(keys),
            )
        )
    table = pandas.DataFrame([row for rows in clips for row in rows])
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(output, index=False)
    both = table[(table.audio_diffuseness < 0.5) & (table.visual_peak >= table.visual_peak.median())]
    print(f"{len(table)} windows from {table.media_id.nunique()} clips -> {output}", flush=True)
    print(table[["audio_diffuseness", "visual_peak"]].describe().to_string(), flush=True)
    print(
        f"audio/visual agreement on {len(both)} windows: "
        f"left {((both.audio_azimuth > 0) == (both.visual_azimuth > 0)).mean():.3f} "
        f"behind {((both.audio_azimuth.abs() > 90) == (both.visual_azimuth.abs() > 90)).mean():.3f}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--context-seconds", type=float, default=3.6)
    parser.add_argument("--total-seconds", type=float, default=6.4)
    parser.add_argument("--stride", type=float, default=2.0)
    parser.add_argument("--label-seconds", type=float, default=1.0)
    parser.add_argument("--video-suffix", default=".mkv")
    args = parser.parse_args()
    main(
        args.root,
        args.output,
        args.split,
        args.context_seconds,
        args.total_seconds,
        args.stride,
        args.label_seconds,
        args.video_suffix,
    )
