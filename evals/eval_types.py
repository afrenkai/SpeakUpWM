from typing import Literal
from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt
from configs.config_types import FrozenModel

CostModality = Literal["video", "audio", "audio_video"]
type AudioVariant = Literal["true", "muted", "shuffled", "swapped"]


class ActionSearchConfig(FrozenModel):
    clips: PositiveInt = 64
    population: PositiveInt = 64
    candidate_batch: PositiveInt = 16
    elites: PositiveInt = 8
    iterations: PositiveInt = 4
    chunk_steps: PositiveInt = 4
    integration_steps: PositiveInt = 4
    momentum: float = Field(default=0.3, ge=0.0, lt=1.0)
    axis_deviation: PositiveFloat = 2.0
    minimum_press_rate: NonNegativeFloat = 0.002
    minimum_motion: NonNegativeFloat = 5.0
    seed: NonNegativeInt = 0
    n_futures: PositiveInt = 4
    audio_variants: tuple[AudioVariant, ...] = ("true",)
    swap_cache: str | None = None
    modalities: tuple[CostModality, ...] | None = None
    tag: str | None = None


type TurnAudio = Literal["true", "muted", "swapped"]


class SoundTurnConfig(FrozenModel):
    probe_clips: PositiveInt = 1024
    negative_steps: tuple[NonNegativeInt, ...] = (4, 12, 20, 28, 35)
    positive_steps: tuple[NonNegativeInt, ...] = (46, 48, 50, 52)
    center_patches: PositiveInt = 4
    weight_decay: NonNegativeFloat = 1e-3
    probe_iterations: PositiveInt = 200
    n_futures: PositiveInt = 4
    integration_steps: PositiveInt = 8
    minimum_turn_degrees: NonNegativeFloat = 30.0
    degrees_per_count: PositiveFloat = 0.022
    strafe_keys: tuple[NonNegativeInt, NonNegativeInt] = (65, 68)
    bootstrap_draws: PositiveInt = 1000
    seed: NonNegativeInt = 0
    audio_variants: tuple[TurnAudio, ...] = ("true", "muted", "swapped")
    tag: str | None = None


class ActionSensitivityConfig(FrozenModel):
    n_futures: PositiveInt = 4
    integration_steps: PositiveInt = 8
    center_patches: PositiveInt = 4
    minimum_turn_degrees: NonNegativeFloat = 30.0
    degrees_per_count: PositiveFloat = 0.022
    strafe_keys: tuple[NonNegativeInt, NonNegativeInt] = (65, 68)
    bootstrap_draws: PositiveInt = 1000
    seed: NonNegativeInt = 0
    guidance: tuple[PositiveFloat, ...] = (1.0,)
    audio_variants: tuple[TurnAudio, ...] = ("true",)
    tag: str | None = None


class TurnAnticipationConfig(FrozenModel):
    horizons: tuple[PositiveInt, ...] = (4, 12, 28)
    kinds: tuple[str, ...] = ("pooled_pair", "column_difference", "shift_correlation")
    max_shift: PositiveInt = 6
    minimum_degrees: NonNegativeFloat = 15.0
    degrees_per_count: PositiveFloat = 0.022
    n_futures: PositiveInt = 16
    integration_steps: PositiveInt = 8
    probe_weight_decay: NonNegativeFloat = 1e-3
    probe_iterations: PositiveInt = 200
    bootstrap_draws: PositiveInt = 1000
    seed: NonNegativeInt = 0
    tag: str | None = None
