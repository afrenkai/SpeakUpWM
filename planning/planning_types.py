from dataclasses import dataclass
from pydantic import NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt
from torch import Tensor
from configs.config_types import FrozenModel


class ControllerConfig(FrozenModel):
    video_components: PositiveInt = 16
    audio_components: PositiveInt = 16
    audio_inputs: bool = True
    audio_steps: PositiveInt = 10
    maximum_turn_degrees: PositiveFloat = 90.0
    degrees_per_count: PositiveFloat = 0.022
    turn_index: NonNegativeInt = 261
    center_patches: PositiveInt = 4
    train_windows: PositiveInt = 2048
    probe_frames_per_clip: PositiveInt = 8
    probe_weight_decay: NonNegativeFloat = 1e-3
    probe_iterations: PositiveInt = 200
    reward_start: NonNegativeInt = 8
    population: PositiveInt = 12
    generations: PositiveInt = 60
    clips_per_generation: PositiveInt = 16
    dream_evaluation_clips: PositiveInt = 128
    clone_ridge: NonNegativeFloat = 1.0
    sigma: PositiveFloat = 0.3
    n_futures: PositiveInt = 1
    integration_steps: PositiveInt = 4
    bootstrap_draws: PositiveInt = 1000
    seed: NonNegativeInt = 0
    tag: str | None = None


@dataclass(frozen=True)
class ControllerInputs:
    video: Tensor
    audio: Tensor
    recorded_turn: Tensor
    context_yaw_error: Tensor


@dataclass(frozen=True)
class Projection:
    video_mean: Tensor
    video_basis: Tensor
    audio_mean: Tensor
    audio_basis: Tensor
    scale: Tensor
