from math import isqrt
from typing import NamedTuple
import torch
from beartype import beartype
from einops import einsum, rearrange
from jaxtyping import Bool, Float, jaxtyped
from torch import Tensor, nn
from torch.nn import functional
from torch.nn.functional import adaptive_avg_pool2d, interpolate


@jaxtyped(typechecker=beartype)
def pool_grid(video: Float[Tensor, "*batch patch feature"], grid: int) -> Float[Tensor, "*batch pooled_patch feature"]:
    side = isqrt(video.shape[-2])
    if side * side != video.shape[-2]:
        raise ValueError("Expected a square patch grid.")
    width = video.shape[-1]
    pixels = video.reshape(-1, side, side, width).movedim(-1, 1)
    pooled = adaptive_avg_pool2d(pixels, (grid, grid))
    output_shape = video.shape[:-2] + (grid * grid, width)
    return pooled.flatten(-2).transpose(-1, -2).reshape(output_shape)


def lift_residual(residual: Tensor, grid: int, side: int, mode: str) -> Tensor:
    coarse = rearrange(residual, "batch time (row col) feature -> (batch time) feature row col", row=grid)
    dense = interpolate(coarse, size=(side, side), mode=mode)
    return rearrange(dense, "(batch time) feature row col -> batch time (row col) feature", batch=residual.shape[0])


class ProjectedView(NamedTuple):
    patches: Float[Tensor, "batch time patch feature"]
    overlap: Bool[Tensor, "batch time patch 1"]


def angular_distance(first: Tensor, second: Tensor) -> Tensor:
    return ((first - second + 180.0).remainder(360.0) - 180.0).abs()


def camera_rays(rows: int, columns: int) -> Tensor:
    vertical, horizontal = torch.meshgrid(
        (torch.arange(rows) + 0.5) * (2 / rows) - 1,
        (torch.arange(columns) + 0.5) * (2 / columns) - 1,
        indexing="ij",
    )
    return torch.stack((horizontal, vertical), dim=-1)


@jaxtyped(typechecker=beartype)
def camera_angles(controls: Float[Tensor, "batch time axis"]) -> Float[Tensor, "batch time 2"]:
    return (controls[..., 1:3].float() * controls[..., :1]).cumsum(dim=1)


@jaxtyped(typechecker=beartype)
def project_camera(
    video: Float[Tensor, "batch patch feature"],
    angles: Float[Tensor, "batch time 2"],
    rays: Float[Tensor, "rows columns 2"],
    extent: float,
) -> ProjectedView:
    rows, columns = rays.shape[:2]
    sample_rays = rays.to(device=video.device, dtype=torch.float32)
    direction = angles.float().deg2rad()[..., None, None, :]
    right, down = direction.unbind(dim=-1)
    vertical_extent = extent * rows / columns
    x = sample_rays[..., 0] * extent
    y = sample_rays[..., 1] * vertical_extent
    # Reproject a target ray after downward pitch and rightward heading changes.
    pitched_y = y * down.cos() + down.sin()
    pitched_z = down.cos() - y * down.sin()
    source_x = x * right.cos() + pitched_z * right.sin()
    depth = pitched_z * right.cos() - x * right.sin()
    safe_depth = depth.clamp_min(1e-4)
    sample_grid = torch.stack((source_x / (extent * safe_depth), pitched_y / (vertical_extent * safe_depth)), dim=-1)
    overlap = (depth > 0) & (sample_grid.abs() <= 1).all(dim=-1)
    source = rearrange(video, "b (h w) f -> b f h w", h=rows)
    frames = angles.shape[1]
    source = rearrange(source[:, None].expand(-1, frames, -1, -1, -1), "b t f h w -> (b t) f h w")
    samples = functional.grid_sample(
        source.float(),
        rearrange(sample_grid, "b t h w xy -> (b t) h w xy"),
        padding_mode="border",
        align_corners=False,
    )
    return ProjectedView(
        rearrange(samples.to(video), "(b t) f h w -> b t (h w) f", t=frames),
        rearrange(overlap, "b t h w -> b t (h w) 1"),
    )


class CameraRotation(nn.Module):
    def __init__(self, grid: int, extent: float) -> None:
        super().__init__()
        self.extent = extent
        self.register_buffer("rays", camera_rays(grid, grid), persistent=False)

    def forward(self, opening: Tensor, controls: Tensor) -> ProjectedView:
        return project_camera(opening, camera_angles(controls), self.rays, self.extent)


class InverseCamera(nn.Module):

    def __init__(self, grid: int, width: int) -> None:
        super().__init__()
        self.grid = grid
        self.readout = nn.Sequential(nn.LayerNorm(grid**2), nn.Linear(grid**2, width), nn.GELU(), nn.Linear(width, 1))

    @jaxtyped(typechecker=beartype)
    def correspondences(
        self, opening: Float[Tensor, "batch patch feature"], ending: Float[Tensor, "batch patch feature"]
    ) -> Float[Tensor, "batch correspondence"]:
        # Average same-row matches. Keep the source and target columns in order to retain the turn direction.
        source = rearrange(functional.normalize(opening.float(), dim=-1), "b (r c) f -> b r c f", r=self.grid)
        target = rearrange(functional.normalize(ending.float(), dim=-1), "b (r c) f -> b r c f", r=self.grid)
        matches = einsum(source, target, "batch row source feature, batch row target feature -> batch source target")
        return matches.flatten(1) / self.grid

    @jaxtyped(typechecker=beartype)
    def forward(
        self, opening: Float[Tensor, "batch patch feature"], ending: Float[Tensor, "batch patch feature"]
    ) -> Float[Tensor, "batch"]:  # noqa: F821
        return self.readout(self.correspondences(opening, ending)).squeeze(-1)
