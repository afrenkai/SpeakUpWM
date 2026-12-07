from pathlib import Path
from typing import Literal, Self
from pydantic import Field, PositiveFloat, PositiveInt
from configs.schema import EncoderConfig, RecordedControlsConfig, Schema


class FineTuneConfig(Schema):
    checkpoint: Path
    output: Path
    caches: tuple[Path, ...]
    recorded_controls: RecordedControlsConfig
    validation_caches: tuple[Path, ...] = ()
    context_audio: Literal["stereo", "muted"] = "stereo"
    adapter_only: bool = False
    context_audio_dropout: float = Field(default=0.0, ge=0.0, le=1.0)
    audio_time_shift: PositiveFloat | None = None
    learning_rate: PositiveFloat = 2e-5
    video_projection_learning_rate: PositiveFloat | None = None
    batch_size: PositiveInt = 1
    accumulation_steps: PositiveInt = 8
    max_steps: PositiveInt = 1000
    checkpoint_steps: PositiveInt = 250
    resume: bool = False
    workers: int = 2
    seed: int = 0


class OpenCS2MouseConfig(Schema):
    mouse_axis: int = 261
    degrees_per_count: PositiveFloat = 0.022


class RecordedTurnConfig(Schema):
    seed: int
    starss_record: PositiveInt
    recordings: tuple[PositiveInt, PositiveInt, PositiveInt]
    windows_per_recording: PositiveInt
    training_windows_per_recording: PositiveInt | None = None
    sphere_recordings: tuple[PositiveInt, PositiveInt, PositiveInt]
    sphere_training_windows: PositiveInt = 1
    context_seconds: PositiveFloat
    future_seconds: PositiveFloat
    minimum_spacing_seconds: PositiveFloat
    field_of_view: PositiveFloat
    turn_degrees: PositiveFloat
    fit_width: PositiveInt
    batch_size: PositiveInt
    epochs: PositiveInt
    patience: PositiveInt
    bootstrap_draws: PositiveInt
    move_cost: PositiveFloat


class StageTwoDataConfig(Schema):
    forecast_steps: PositiveInt
    turn_steps: PositiveInt
    training_turn_degrees: tuple[PositiveFloat, PositiveFloat]
    evaluation_turn_degrees: PositiveFloat
    field_of_view_degrees: PositiveFloat
    cases_per_recording: dict[Literal["train", "validation", "test"], PositiveInt]
    game_clips_per_stratum: dict[Literal["train", "validation", "test"], PositiveInt]
    game_hold_degrees: PositiveFloat
    game_turn_degrees: PositiveFloat
    held_out_game_match: str
    held_out_media_tokens: tuple[str, ...] = ()
    synthetic_scenes: PositiveInt | None = None
    source_clips: dict[str, PositiveInt] | None = None
    source_catalogs: dict[str, Path] = Field(default_factory=dict)
    minimum_game_ticks: PositiveInt = 4

    def encoder_for_forecast(self, encoder: EncoderConfig) -> EncoderConfig:
        return encoder.model_copy(update={"total_frames": encoder.context_frames + self.forecast_steps})


class StageTwoEvaluationConfig(Schema):
    euler_steps: PositiveInt
    fit_width: PositiveInt
    move_cost: PositiveFloat
    bootstrap_draws: PositiveInt


class SyntheticAcousticsConfig(Schema):
    ear_spacing_m: PositiveFloat
    sound_speed_m_per_s: PositiveFloat
    ear_level_db: PositiveFloat


class StageTwoConfig(Schema):
    data: StageTwoDataConfig
    fit: FineTuneConfig
    evaluation: StageTwoEvaluationConfig
    training_epochs: PositiveInt | None = None
    observational_caches: tuple[Path, ...] = ()


class CameraProjectionConfig(Schema):
    field_of_view: float = Field(gt=0, lt=180)
    overlap_residual: PositiveFloat
    uncovered_residual: PositiveFloat


class TransitionModelConfig(Schema):
    width: PositiveInt
    layers: PositiveInt
    heads: PositiveInt
    grid: PositiveInt
    chunk: PositiveInt
    camera: CameraProjectionConfig | None = None


class TransitionFitConfig(Schema):
    output: Path
    model: TransitionModelConfig
    epochs: PositiveInt
    single_batch: PositiveInt
    paired_batch: PositiveInt
    workers: int = Field(ge=0)
    learning_rate: PositiveFloat
    audio_dropout: float = Field(ge=0, le=1)
    audio_weight: PositiveFloat
    rollout_weight: PositiveFloat
    pairing_weight: PositiveFloat
    pairing_temperature: PositiveFloat
    paired_sources: tuple[str, ...]
    warm_start: Path | None = None
    expand_control_projection: bool = False
    keep_video_projection: bool = False


class TransitionConfig(StageTwoConfig):
    transition: TransitionFitConfig

    @classmethod
    def from_fit(cls, fit: Path) -> Self:
        return cls.model_validate_json((fit / "config.json").read_text())


class TransitionRefinementConfig(Schema):
    warm_start: Path
    validation: Path
    inverse_width: PositiveInt
    inverse_epochs: PositiveInt
    inverse_batch: PositiveInt
    inverse_learning_rate: PositiveFloat
    minimum_sign_accuracy: float = Field(gt=0.5, le=1)
    difference_weight: PositiveFloat
    inverse_weight: PositiveFloat


class TransitionRefinedRunConfig(TransitionConfig):
    refinement: TransitionRefinementConfig
