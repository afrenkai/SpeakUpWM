import numpy as np
import torch
from jaxtyping import Float
from numpy.typing import NDArray
from torch import Tensor
from SpeakUp.configs.stage_2.stage_2_schema import SyntheticAcousticsConfig


def box_intersection(
    origin: NDArray[np.float64],
    rays: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    parallel = np.abs(rays) < 1e-10
    inverse = np.divide(1.0, rays, out=np.zeros_like(rays), where=~parallel)
    from_lower = (lower - origin) * inverse
    from_upper = (upper - origin) * inverse
    near = np.where(parallel, -np.inf, np.minimum(from_lower, from_upper))
    far = np.where(parallel, np.inf, np.maximum(from_lower, from_upper))
    entrance, exit_distance = near.max(axis=-1), far.min(axis=-1)
    outside = (parallel & ((origin < lower) | (origin > upper))).any(axis=-1)
    hit = (~outside) & (exit_distance >= np.maximum(entrance, 0.0))
    entering = entrance >= 0.0
    distance = np.where(entering, entrance, exit_distance)
    face = np.where(entering, near.argmax(axis=-1), far.argmin(axis=-1))
    return np.where(hit, distance, np.inf), face


def render_view(
    scene_seed: int,
    yaw_degrees: float,
    image_size: int,
    fov_degrees: float,
    source_bearing: float | None = None,
) -> NDArray[np.uint8]:
    if image_size < 1 or not 0.0 < fov_degrees < 180.0:
        raise ValueError("Use a positive image size and a field of view between 0 and 180 degrees.")
    rng = np.random.default_rng(scene_seed)
    origin = np.array([0.0, 1.55, 0.0])
    half_width, ceiling, rear = rng.uniform([3.4, 2.7, 5.8], [4.6, 3.4, 7.4])
    lower = np.array([-half_width, 0.0, -2.1])
    upper = np.array([half_width, ceiling, rear])
    sensor = ((np.arange(image_size) + 0.5) * (2.0 / image_size) - 1.0) * np.tan(np.deg2rad(fov_degrees) / 2.0)
    right, up = np.meshgrid(sensor, -sensor)
    sine, cosine = np.sin(np.deg2rad(yaw_degrees)), np.cos(np.deg2rad(yaw_degrees))
    rays = np.stack((cosine * right + sine, up, cosine - sine * right), axis=-1)
    distance, face = box_intersection(origin, rays, lower, upper)
    material = np.where(face == 1, np.where(up < 0.0, 0, 1), 2)

    # Offset the furniture in world coordinates so it stays fixed as the camera turns.
    furniture = (
        ((-0.73 * half_width, 0.0, 3.6), (0.88, 2.25, 0.7)),
        ((0.54 * half_width, 0.0, 2.8), (1.20, 0.8, 1.25)),
        ((-0.32 * half_width, 0.0, rear - 0.65), (0.74, 1.06, 0.52)),
        ((0.66 * half_width, 0.0, rear - 1.12), (0.51, 1.97, 0.51)),
    )
    for index, (center, size) in enumerate(furniture, start=3):
        dimensions = np.asarray(size)
        foot = np.asarray(center) + np.array([rng.uniform(-0.18, 0.18), 0.0, rng.uniform(-0.22, 0.22)])
        corner = foot - dimensions * np.array([0.5, 0.0, 0.5])
        hit_distance, hit_face = box_intersection(origin, rays, corner, corner + dimensions)
        closer = hit_distance < distance
        distance = np.where(closer, hit_distance, distance)
        face = np.where(closer, hit_face, face)
        material = np.where(closer, index, material)

    if source_bearing is not None:
        angle = np.deg2rad(source_bearing)
        beacon = np.array([2.0 * np.sin(angle), 1.25, 2.0 * np.cos(angle)])
        half = np.array([0.11, 0.24, 0.11])
        hit, hit_face = box_intersection(origin, rays, beacon - half, beacon + half)
        closer = hit < distance
        distance = np.where(closer, hit, distance)
        face = np.where(closer, hit_face, face)
        material = np.where(closer, 7, material)

    points = origin + distance[..., None] * rays
    world_x, world_y, world_z = np.moveaxis(points, -1, 0)
    palette = np.array(
        [
            [159, 117, 76],
            [221, 219, 203],
            [190, 199, 185],
            [100, 48, 31],
            [34, 96, 83],
            [196, 116, 38],
            [47, 64, 99],
            [229, 52, 145],
        ],
        dtype=np.float64,
    )
    palette += rng.uniform(-15.0, 15.0, palette.shape)
    rgb = palette[material]

    # Surface marks use intersected world points so texture tracks view geometry.
    board = np.floor(world_x * 2.2)
    plank_end = (world_z + 0.34 * board) % 1.08
    floor_seam = ((world_x * 2.2) % 1.0 < 0.045) | (plank_end < 0.025)
    horizontal = np.where(face == 0, world_z, world_x)
    wall_panel = ((horizontal + 1.3) % 1.48 < 0.69) & (world_y > 0.9) & (world_y < 1.85)
    walls = material == 2
    rgb[walls & wall_panel] *= np.array([0.69, 0.81, 0.78])
    rgb[walls & (world_y < 0.19)] *= 0.69
    rgb[(material == 0) & floor_seam] *= 0.59
    furniture_line = (world_y * 3.8) % 1.0 < 0.07
    rgb[(material >= 3) & furniture_line] *= 0.67

    grain = 1.0 + 0.038 * np.sin(39.0 * world_x + 33.0 * world_y) * np.cos(47.0 * world_z)
    facing = np.take_along_axis(np.abs(rays), face[..., None], axis=-1)[..., 0]
    light = np.clip(0.96 - 0.059 * distance + 0.13 * facing, 0.37, 1.07)
    return np.rint(np.clip(rgb * (grain * light)[..., None], 0.0, 255.0)).astype(np.uint8)


def render_stereo(
    mono: NDArray[np.floating],
    headings: NDArray[np.floating],
    bearing: float,
    rate: int,
    samples_per_frame: int,
    settings: SyntheticAcousticsConfig,
) -> Float[Tensor, "2 samples"]:
    samples = np.arange(len(headings) * samples_per_frame, dtype=np.float64)
    angles = np.interp(samples, np.arange(len(headings)) * samples_per_frame, headings)
    lateral = np.sin(np.deg2rad(bearing - angles))
    delay = rate * settings.ear_spacing_m / settings.sound_speed_m_per_s
    amplitude = 10 ** (settings.ear_level_db * lateral / 40)
    # Keep the mean squared gain across the ears constant as their levels change.
    normalization = np.sqrt((amplitude**2 + amplitude**-2) / 2)
    ticks = np.arange(len(mono))
    left = np.interp((samples - delay * (1 + lateral) / 2) % len(mono), ticks, mono, period=len(mono))
    right = np.interp((samples - delay * (1 - lateral) / 2) % len(mono), ticks, mono, period=len(mono))
    stereo = np.stack((left / amplitude, right * amplitude)) / normalization
    return torch.from_numpy(stereo.astype(np.float32))
