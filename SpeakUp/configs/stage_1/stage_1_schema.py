from typing import Literal
from pydantic import Field, PositiveInt
from SpeakUp.models.schema import EncoderConfig, ModelSettings, Schema


class SourceConfig(Schema):
    root: str
    audio_root: str | None = None
    splits: str
    media: str | None = None
    samples: str | None = None
    audio: str | None = None
    ambisonic: str | None = None
    weight: float = 0.0
    repeats: float = 1.0


class DatasetConfig(Schema):
    sources: dict[str, SourceConfig] = Field(default_factory=dict)
    durations: str | None = None
    segment_frames: int = 96
    window_stride: int = 16
    shuffle_windows: int = 96
    clips: int = 64
    validation_clips: int = 0
    seed: int = 0
    mirror_probability: float = 0.0
    workers: int = 6
    attempts: int = 16

    def windows_per_segment(self, encoder: EncoderConfig) -> int:
        """
        Count complete windows, including the one starting at frame zero.

        @param: encoder - Encoder defining the full clip length. (EncoderConfig)

        Returns:
            int - Number of overlapping windows in one segment.
        """
        return (self.segment_frames - encoder.total_frames) // self.window_stride + 1


class OptimizerConfig(Schema):
    """Optimizers used (dion3) and scheduler"""
    name: Literal["dion3", "adamw"] = "dion3"
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 2000
    schedule: Literal["cosine", "wsd"] = "wsd"
    decay_fraction: float = 0.2
    final_learning_rate_fraction: float = 0.0
    gradient_clip: float = 1.0


class TrainerConfig(Schema):
    output: str
    batch_size: int = 3
    global_batch: int = 144
    max_steps: int = 70000
    precision: Literal["fp32", "bf16"] = "bf16"
    device: Literal["cuda", "cpu"] = "cuda"
    activation_checkpointing: bool = False
    compile: bool = False
    compile_encoders: bool = False
    ema_decay: float = 0.999
    log_every: int = 25
    eval_steps: int = 5000
    checkpoint_steps: int = 500
    checkpoint_limit: int = 4
    milestone_steps: PositiveInt | None = None
    normalizer_from: str
    wandb_project: str = "Speakup"
    wandb_mode: Literal["online", "offline", "disabled"] = "disabled"


class PretrainConfig(ModelSettings, Schema):
    encoder: EncoderConfig = Field(default_factory=EncoderConfig)
    data: DatasetConfig
    optimizer: OptimizerConfig = OptimizerConfig()
    trainer: TrainerConfig
