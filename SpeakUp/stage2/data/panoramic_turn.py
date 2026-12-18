from dataclasses import dataclass
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional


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
