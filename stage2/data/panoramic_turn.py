import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional
from stage2.configs.schema import RecordedTurnConfig


@dataclass(frozen=True)
class TurnWindow:
    dataset: str
    split: str
    recording: str
    group: str
    cutoff: float
    heading: float
    source: float | None
    event_class: int | None


def angle(value: float) -> float:
    return (value + 180) % 360 - 180


def starss_windows(
    metadata: Path,
    recording: str,
    split: str,
    group: str,
    end: float,
    settings: RecordedTurnConfig,
    rng: np.random.Generator,
) -> list[TurnWindow]:
    points: dict[int, list[tuple[int, int, float, float]]] = {}
    for row in csv.reader(metadata.read_text().splitlines()):
        if len(row) >= 5:
            frame, event, identity, azimuth, elevation = row[:5]
            points.setdefault(int(frame), []).append((int(event), int(identity), -float(azimuth), float(elevation)))
    anchors = []
    for frame, events in points.items():
        if len(events) != 1 or frame / 10 < settings.context_seconds or frame / 10 + settings.future_seconds >= end:
            continue
        event, identity, bearing, altitude = events[0]
        if abs(altitude) > 25:
            continue
        frames = [points.get(frame + offset, []) for offset in range(-4, round(settings.future_seconds * 10) + 1)]
        if all(
            len(current) == 1 and current[0][:2] == (event, identity) and abs(angle(current[0][2] - bearing)) <= 15
            for current in frames
        ):
            anchors.append((frame, event, bearing))
    rng.shuffle(anchors)
    cuts: list[tuple[int, int, float]] = []
    budget = settings.windows_per_recording
    if split == "train" and settings.training_windows_per_recording is not None:
        budget = settings.training_windows_per_recording
    for anchor in anchors:
        if all(abs(anchor[0] - other[0]) >= 10 * settings.minimum_spacing_seconds for other in cuts):
            cuts.append(anchor)
        if len(cuts) == budget:
            break
    outputs = []
    for frame, event, bearing in sorted(cuts):
        for offset in (-rng.uniform(51, 76), rng.uniform(-17, 17), rng.uniform(51, 76)):
            outputs.append(
                TurnWindow("starss23", split, recording, group, frame / 10, angle(bearing - offset), bearing, event)
            )
    return outputs


def perspective(images: Tensor, headings: Tensor, size: int, field_of_view: float) -> Tensor:
    images = images.float()
    radius = np.tan(np.deg2rad(field_of_view) / 2)
    sensor = ((torch.arange(size, device=images.device) + 0.5) * 2 / size - 1) * radius
    y, x = torch.meshgrid(sensor, sensor, indexing="ij")
    longitude = torch.atan(x)[None] + headings.to(images).deg2rad()[:, None, None]
    latitude = torch.atan2(y, torch.sqrt(1 + x.square()))
    # Pad the panorama by one column at each end so interpolation is continuous at the seam.
    width = images.shape[-1]
    padded = torch.cat((images[..., -1:], images, images[..., :1]), dim=-1)
    azimuth = (torch.remainder(longitude + torch.pi, 2 * torch.pi) / torch.pi - 1) * width / (width + 2)
    elevation = (2 * latitude / torch.pi).expand_as(azimuth)
    grid = torch.stack((azimuth, elevation), dim=-1)
    return functional.grid_sample(padded, grid, mode="bilinear", padding_mode="border", align_corners=False)


def rotate_foa(waveform: Tensor, headings: Tensor) -> Tensor:
    omni, left, up, front = waveform.unbind(dim=-2)
    sine = headings.to(waveform).deg2rad().sin()[..., None]
    cosine = headings.to(waveform).deg2rad().cos()[..., None]
    lateral = left * cosine + front * sine
    forward = front * cosine - left * sine
    return torch.stack((omni + lateral, omni - lateral, up, forward), dim=-2)
