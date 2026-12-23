from pathlib import Path
from typing import Literal
from pydantic import Field, PositiveFloat, PositiveInt
from SpeakUp.models.schema import EncoderConfig, RecordedControlsConfig, Schema


class FineTuneConfig(Schema):
    """Select the base checkpoint, training sources and weights to fine-tune. Fine tune performed with audio dropout and accordingly ranking weight controls to measure strength.
    """

    checkpoint: Path
    output: Path
    sources: tuple[str, ...]
    validation_sources: tuple[str, ...] = ()
    observational_sources: tuple[str, ...] = ()
    recorded_controls: RecordedControlsConfig
    context_audio: Literal["stereo", "muted"] = "stereo"
    adapter_only: bool = False
    attention_rank: PositiveInt | None = None
    attention_learning_rate: PositiveFloat = 1e-4
    context_audio_dropout: float = Field(default=0.0, ge=0.0, le=1.0)
    ranking_weight: float = Field(default=0.0, ge=0.0)
    ranking_temperature: PositiveFloat = 0.05
    audio_time_shift: PositiveFloat | None = None
    learning_rate: PositiveFloat = 2e-5
    control_learning_rate: PositiveFloat | None = None
    action_projection_learning_rate: PositiveFloat | None = None
    diffusion_head_learning_rate: PositiveFloat | None = None
    video_projection_learning_rate: PositiveFloat | None = None
    batch_size: PositiveInt = 1
    accumulation_steps: PositiveInt = 8
    max_steps: PositiveInt = 1000
    checkpoint_steps: PositiveInt = 250
    recompile_limit: PositiveInt = 16
    resume: bool = False
    workers: int = 2
    seed: int = 0


class SyntheticAcousticsConfig(Schema):
    """Set the ear separation, speed of sound and level difference"""
    ear_spacing_m: PositiveFloat = 0.18
    sound_speed_m_per_s: PositiveFloat = 343.0
    ear_level_db: PositiveFloat = 8.0


class StageTwoDataConfig(Schema):
    """Define the recording splits and the camera movement within each forecast.
    """

    forecast_steps: PositiveInt
    turn_steps: PositiveInt
    training_turn_degrees: tuple[PositiveFloat, PositiveFloat]
    evaluation_turn_degrees: PositiveFloat
    field_of_view_degrees: PositiveFloat
    cases_per_recording: dict[Literal["train", "validation", "test"], PositiveInt]
    game_hold_degrees: PositiveFloat
    held_out_game_match: str
    held_out_media_tokens: tuple[str, ...] = ()
    synthetic_scenes: PositiveInt | None = None
    synthetic_sounds: Path | None = None
    acoustics: SyntheticAcousticsConfig = SyntheticAcousticsConfig()
    panorama_media: Path | None = None
    panorama_recordings: dict[Literal["train", "validation", "test"], PositiveInt] = Field(default_factory=dict)
    minimum_spacing_seconds: PositiveFloat = 1.5
    source_clips: dict[str, PositiveInt] = Field(default_factory=dict)
    source_catalogs: dict[str, Path] = Field(default_factory=dict)
    minimum_game_ticks: PositiveInt = 4

    def encoder_for_forecast(self, encoder: EncoderConfig) -> EncoderConfig:
        """
        Return a copy of the observed frames and forecast.

        @param: encoder - Base encoder configuration. (EncoderConfig)

        Returns:
            EncoderConfig - Copy with the same context and a stage-two forecast length.
        """
        return encoder.model_copy(update={"total_frames": encoder.context_frames + self.forecast_steps})


class StageTwoEvaluationConfig(Schema):
    euler_steps: PositiveInt
    bootstrap_draws: PositiveInt


class StageTwoConfig(Schema):
    data: StageTwoDataConfig
    fit: FineTuneConfig
    evaluation: StageTwoEvaluationConfig
    training_epochs: PositiveInt | None = None
