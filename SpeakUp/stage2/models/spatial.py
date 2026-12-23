"""Project panoramas, rotate spatial audio and score targets in camera coordinates."""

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
    """
    Resize a flattened square patch grid to the requested side length.

    Interpolate the two spatial axes independently of the feature channels. The returned patch axis
    contains grid squared entries in row-major order.

    @param: video - Features with a flattened square patch axis before the feature axis. (Tensor)
    @param: grid - Output side length in patches. (int)
    @param: mode - Interpolation method. (str)

    Returns:
        Tensor - Resized features with the original leading axes and a flattened patch grid.
    """
    side = isqrt(video.shape[-2])
    images = rearrange(video, "... (row col) feature -> (...) feature row col", row=side, col=side)
    resized = functional.interpolate(images, size=grid, mode=mode)
    return resized.flatten(2).transpose(1, 2).reshape(*video.shape[:-2], grid**2, video.shape[-1])


@jaxtyped(typechecker=beartype)
def pairwise_mae(
    predicted: Float[Tensor, "*batch prediction patch feature"],
    observed: Float[Tensor, "*batch target patch feature"],
) -> Float[Tensor, "*batch prediction target"]:
    """
    Compute the mean absolute patch error for every predicted and recorded view pair.

    @param: predicted - Forecast views indexed by candidate. (Tensor)
    @param: observed - Recorded views indexed by target. (Tensor)

    Returns:
        Tensor - Error matrix with one row per prediction and one column per target.
    """
    x, y = (values.float().flatten(-2) for values in (predicted, observed))
    return torch.cdist(x, y, p=1) / x.shape[-1]


def camera_rays(rows: int, columns: int) -> Tensor:
    """
    Normalized coordinates at pixel centers.

    @param: rows - Output image height. (int)
    @param: columns - Output image width. (int)

    Returns:
        Tensor - Grid of normalized horizontal and vertical pixel centers.
    """
    identity = torch.eye(2, 3)[None]
    return functional.affine_grid(identity, (1, 1, rows, columns), align_corners=False)[0]


@jaxtyped(typechecker=beartype)
def perspective(
    images: Shaped[Tensor, "batch channel height width"],
    headings: Float[Tensor, "batch"],  # noqa: F821
    size: int,
    field_of_view: float,
) -> Float[Tensor, "batch channel size size"]:
    """
    Sample a square perspective view from each panorama at the supplied heading in degrees.

    @param: images - Batch of equirectangular images. (Tensor)
    @param: headings - Camera yaw in degrees for each image. (Tensor)
    @param: size - Output side length in pixels. (int)
    @param: field_of_view - Angular width of the crop in degrees. (float)

    Returns:
        Tensor - Square perspective crops with the input channels preserved.
    """
    x, y = (camera_rays(size, size).to(images.device) * tan(radians(field_of_view) / 2)).unbind(-1)
    yaw = headings.to(x).deg2rad()[:, None, None]
    longitude = (x.atan() + yaw) / torch.pi
    latitude = 2 * torch.atan2(y, (1 + x.square()).sqrt()) / torch.pi
    width = images.shape[-1]
    # Wrap the panorama seam so interpolation at 180 degrees blends the last column with the first.
    padded = functional.pad(images.float(), (1, 1, 0, 0), mode="circular")
    azimuth = ((longitude + 1) % 2 - 1) * width / (width + 2)
    grid = torch.stack((azimuth, latitude.expand_as(azimuth)), dim=-1)
    return functional.grid_sample(padded, grid, padding_mode="border", align_corners=False)


@jaxtyped(typechecker=beartype)
def rotate_foa(
    waveform: Float[Tensor, "batch 4 samples"], headings: Float[Tensor, "batch"]  # noqa: F821
) -> Float[Tensor, "batch 4 samples"]:
    """
    Rotate first-order ambisonic audio into the camera's frame of reference.

    The input channels are omnidirectional, left, up and front. Rotate the horizontal components by the
    heading in degrees, then mix the lateral signal into opposite ears. Return left, right, up and front.

    @param: waveform - Four-channel first-order ambisonic samples. (Tensor)
    @param: headings - Camera heading in degrees for each waveform. (Tensor)

    Returns:
        Tensor - Camera-relative left, right, up and front signals.
    """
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
    """
    Return a visibility score of zero or one for each candidate yaw at the turn endpoint.

    The target angles and yaw are in degrees. Wrap the horizontal difference across the panorama seam.
    Near the sides of a perspective image, the same elevation projects farther from the center.

    @param: yaw - Candidate rotations in degrees for each scene. (Tensor)
    @param: endpoint - Final target azimuth and elevation in degrees relative to the initial view.
        (Tensor)
    @param: field_of_view - Angular width of the square view in degrees. (float)

    Returns:
        Tensor - Floating-point visibility indicator for each scene and candidate.
    """
    relative = (endpoint[:, :1] - yaw + 180) % 360 - 180
    half = field_of_view / 2
    # At oblique bearings the same elevation projects farther from the vertical center.
    vertical_limit = relative.deg2rad().cos() * yaw.new_tensor(half).deg2rad().tan()
    return ((relative.abs() <= half) & (endpoint[:, 1:].deg2rad().tan().abs() <= vertical_limit)).float()
