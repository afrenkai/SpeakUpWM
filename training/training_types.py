from typing import Literal, Self
from pydantic import AliasChoices, Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt, model_validator
from configs.config_types import FrozenModel
from data.data_types import DatasetConfig
from models.encoder_types import EncoderConfig
from models.model_types import WorldModelConfig

type OptimizerName = Literal["muon", "gns_muon", "gns_muon_ampere", "dion3", "adamw"]


type ObjectiveMode = Literal["audio_visual", "video_only", "audio_only"]


class SlimLsdConfig(FrozenModel):
    start: NonNegativeInt = 0
    weight: NonNegativeFloat = 0.0
    maximum_gap: float = Field(default=1.0, gt=0.0, le=1.0)
    ramp_steps: PositiveInt = 200
    diagonal_fraction: float = Field(default=0.1, ge=0.0, le=1.0)
    maximum_end_time: float = Field(default=0.95, gt=0.0, le=1.0)
    adaptive_power: NonNegativeFloat = 0.75


class ModalityDropoutConfig(FrozenModel):
    audio_context: float = Field(default=0.0, ge=0.0, lt=1.0)
    video_context: float = Field(default=0.0, ge=0.0, lt=1.0)

    @model_validator(mode="after")
    def validate_total(self) -> Self:
        assert self.audio_context + self.video_context < 1.0
        return self


class InverseDynamicsConfig(FrozenModel):
    weight: NonNegativeFloat = 0.0
    hidden_dimension: PositiveInt = 256
    key_indices: tuple[NonNegativeInt, ...] = (87, 65, 83, 68, 32, 17, 256, 257)
    axis_indices: tuple[NonNegativeInt, ...] = (261, 262)
    turn_index: NonNegativeInt | None = None
    turn_deadzone_counts: NonNegativeFloat = 20.0
    predicted_time_weighting: bool = True
    predicted_minimum_time: float = Field(default=0.0, ge=0.0, lt=1.0)


class LateTargetConfig(FrozenModel):
    start: NonNegativeInt = 0
    weight: PositiveFloat = 1.0


class MirrorMarginConfig(FrozenModel):
    weight: NonNegativeFloat = 0.0
    margin: NonNegativeFloat = 0.05
    batch_fraction: float = Field(default=0.5, gt=0.0, le=1.0)
    turn_index: NonNegativeInt = 261
    strafe_keys: tuple[NonNegativeInt, NonNegativeInt] = (65, 68)
    minimum_turn_counts: NonNegativeFloat = 680.0


class ObjectiveConfig(FrozenModel):
    mode: ObjectiveMode = "audio_visual"
    time_shift: PositiveFloat | None = None
    action_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    context_noise: float = Field(default=0.0, ge=0.0, lt=1.0)
    audio_step_pooling: bool = False
    spatial_audio_target: bool = True
    slim_lsd: SlimLsdConfig = Field(default_factory=SlimLsdConfig)
    modality_dropout: ModalityDropoutConfig = Field(default_factory=ModalityDropoutConfig)
    inverse_dynamics: InverseDynamicsConfig = Field(default_factory=InverseDynamicsConfig)
    mirror_margin: MirrorMarginConfig = Field(default_factory=MirrorMarginConfig)
    late_target: LateTargetConfig = Field(default_factory=LateTargetConfig)


class OptimizerConfig(FrozenModel):
    name: OptimizerName = "muon"
    learning_rate: PositiveFloat = 2e-4
    weight_decay: NonNegativeFloat = 0.1
    warmup_steps: NonNegativeInt = 2000
    final_learning_rate_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    schedule: Literal["cosine", "wsd"] = "cosine"
    decay_fraction: float = Field(default=0.2, gt=0.0, le=1.0)
    gradient_clip: NonNegativeFloat = 1.0
    betas: tuple[PositiveFloat, PositiveFloat] = (0.9, 0.999)


class ProbeConfig(FrozenModel):
    caches: tuple[str, ...] = ()
    every: PositiveInt = 1000
    clips: PositiveInt = 64
    batch_size: PositiveInt = 8
    n_futures: PositiveInt = Field(default=4, validation_alias=AliasChoices("n_futures", "members"))
    integration_steps: PositiveInt = 8
    snapshot: bool = False


class TrainerConfig(FrozenModel):
    output: str
    epochs: PositiveInt = 1
    batch_size: PositiveInt = 8
    gradient_accumulation: PositiveInt = 1
    global_batch: PositiveInt | None = None
    precision: Literal["fp32", "bf16"] = "bf16"
    device: Literal["cuda", "cpu"] = "cuda"
    activation_checkpointing: bool = False
    ema_decay: float = Field(default=0.999, ge=0.0, lt=1.0)
    normalizer_clips: PositiveInt = 1024
    log_every: PositiveInt = 25
    eval_steps: PositiveInt = 500
    checkpoint_steps: PositiveInt = 250
    checkpoint_limit: PositiveInt = 2
    max_steps: NonNegativeInt = 0
    initialize_from: str | None = None
    normalizer_from: str | None = None
    compile_encoders: bool = False
    wandb_project: str = "speakup-stage1"
    wandb_mode: Literal["online", "offline", "disabled"] = "offline"
    compile: bool = False
    recompile_limit: PositiveInt = 512
    probe: ProbeConfig = Field(default_factory=ProbeConfig)


class PretrainConfig(FrozenModel):
    data: DatasetConfig
    encoder: EncoderConfig = Field(default_factory=EncoderConfig)
    model: WorldModelConfig
    objective: ObjectiveConfig = Field(default_factory=ObjectiveConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    trainer: TrainerConfig
