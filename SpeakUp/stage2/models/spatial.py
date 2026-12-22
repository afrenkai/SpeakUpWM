from math import isqrt, radians, tan
import torch
from beartype import beartype
from einops import rearrange
from jaxtyping import Float, Shaped, jaxtyped
from torch import Tensor
from torch.nn import functional


@jaxtyped(typechecker=beartype)
def resize_grid(
    video: Float[Tensor, "*batch patch feature"], grid: int, mode: str = "area"
) -> Float[Tensor, "*batch resized_patch feature"]:
    side = isqrt(video.shape[-2])
    images = rearrange(video, "... (row col) feature -> (...) feature row col", row=side, col=side)
    resized = functional.interpolate(images, size=grid, mode=mode)
    return resized.flatten(2).transpose(1, 2).reshape(*video.shape[:-2], grid**2, video.shape[-1])


@jaxtyped(typechecker=beartype)
def pairwise_mae(
    predicted: Float[Tensor, "*batch prediction patch feature"],
    observed: Float[Tensor, "*batch target patch feature"],
) -> Float[Tensor, "*batch prediction target"]:
    x, y = (values.float().flatten(-2) for values in (predicted, observed))
    return torch.cdist(x, y, p=1) / x.shape[-1]


def camera_rays(rows: int, columns: int) -> Tensor:
    identity = torch.eye(2, 3)[None]
    return functional.affine_grid(identity, (1, 1, rows, columns), align_corners=False)[0]


@jaxtyped(typechecker=beartype)
def perspective(
    images: Shaped[Tensor, "batch channel height width"],
    headings: Float[Tensor, "batch"],  # noqa: F821
    size: int,
    field_of_view: float,
) -> Float[Tensor, "batch channel size size"]:
    x, y = (camera_rays(size, size).to(images.device) * tan(radians(field_of_view) / 2)).unbind(-1)
    yaw = headings.to(x).deg2rad()[:, None, None]
    longitude = (x.atan() + yaw) / torch.pi
    latitude = 2 * torch.atan2(y, (1 + x.square()).sqrt()) / torch.pi
    width = images.shape[-1]
    padded = functional.pad(images.float(), (1, 1, 0, 0), mode="circular")
    azimuth = ((longitude + 1) % 2 - 1) * width / (width + 2)
    grid = torch.stack((azimuth, latitude.expand_as(azimuth)), dim=-1)
    return functional.grid_sample(padded, grid, padding_mode="border", align_corners=False)


@jaxtyped(typechecker=beartype)
def rotate_foa(
    waveform: Float[Tensor, "batch 4 samples"], headings: Float[Tensor, "batch"]  # noqa: F821
) -> Float[Tensor, "batch 4 samples"]:
    omni, left, up, front = waveform.unbind(dim=1)
    yaw = headings.to(waveform).deg2rad()[:, None]
    sine, cosine = yaw.sin(), yaw.cos()
    lateral = left * cosine + front * sine
    forward = front * cosine - left * sine
    return torch.stack((omni + lateral, omni - lateral, up, forward), dim=1)


@jaxtyped(typechecker=beartype)
def in_view(
    yaw: Float[Tensor, "scene sample"],
    endpoint: Float[Tensor, "scene 2"],
    field_of_view: float,
) -> Float[Tensor, "scene sample"]:
    relative = (endpoint[:, :1] - yaw + 180) % 360 - 180
    half = field_of_view / 2
    vertical_limit = relative.deg2rad().cos() * yaw.new_tensor(half).deg2rad().tan()
    return ((relative.abs() <= half) & (endpoint[:, 1:].deg2rad().tan().abs() <= vertical_limit)).float()
