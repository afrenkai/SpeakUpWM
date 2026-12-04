from pathlib import Path
from typing import Literal, Self
from pydantic import BaseModel, ConfigDict, PositiveFloat


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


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

    sources: dict[str, SourceConfig] = {}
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


class EncoderConfig(Schema):
    video_model: str = "vit_base_patch16_dinov3.lvd1689m"
    video_layers: tuple[int, ...] = (3, 6, 9, 12)
    video_dimension: int = 768
    image_size: int = 256
    video_rate: int = 10
    audio_model: str = "mispeech/dasheng-base"
    audio_dimension: int = 768
    audio_frame_repeat: int = 2
    audio_tokens_per_step: int = 5
    audio_channels: int = 3
    sample_rate: int = 48000
    semantic_sample_rate: int = 16000
    spatial_mel_bands: int = 64
    maximum_interaural_delay: float = 0.001
    context_frames: int = 36
    total_frames: int = 64
    bfloat16: bool = False


class StageConfig(Schema):
    hidden_dimension: int
    heads: int
    layers: int


class RecordedControlsConfig(Schema):
    buttons: int = 261
    axis_scales: tuple[PositiveFloat, ...]
    validity_flag: bool = False


class WorldModelConfig(Schema):
    action_dimension: int = 64
    attention_backend: Literal["auto", "sdpa", "flex", "flex_flash"] = "auto"
    spatial_grid: tuple[int, int] = (16, 16)
    backbone: StageConfig
    diffusion_head: StageConfig
    mlp_ratio: float = 2.0
    recorded_controls: RecordedControlsConfig | None = None

    def grid_for_image_size(self, encoder: EncoderConfig, image_size: int) -> tuple[int, int]:
        rows, columns = self.spatial_grid
        if rows != columns or rows < 1 or encoder.image_size < rows or encoder.image_size % rows:
            raise ValueError("Larger-grid inference requires a square grid of whole patches.")
        patch_size = encoder.image_size // rows
        if image_size < encoder.image_size or image_size % patch_size:
            raise ValueError(f"Image size must be at least {encoder.image_size} and divisible by {patch_size}.")

        grid_size = image_size // patch_size
        return grid_size, grid_size


class ObjectiveConfig(Schema):
    time_shift: float = 3.0
    audio_time_shift: PositiveFloat | None = None
    context_noise: float = 0.0
    video_context_dropout: float = 0.0
    context_audio: Literal["all", "stereo", "muted"] = "all"


class OptimizerConfig(Schema):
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
    milestone_steps: int = 5000
    normalizer_from: str
    wandb_project: str = "Speakup"
    wandb_mode: Literal["online", "offline", "disabled"] = "offline"


class PretrainConfig(Schema):
    data: DatasetConfig
    encoder: EncoderConfig = EncoderConfig()
    model: WorldModelConfig
    objective: ObjectiveConfig = ObjectiveConfig()
    optimizer: OptimizerConfig = OptimizerConfig()
    trainer: TrainerConfig

    @classmethod
    def from_checkpoint(cls, checkpoint: Path) -> Self:
        return cls.model_validate_json((checkpoint.parent / "config.json").read_text())
