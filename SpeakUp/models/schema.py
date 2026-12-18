from pathlib import Path
from typing import Literal, Self
from pydantic import BaseModel, ConfigDict, PositiveFloat


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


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

    @property
    def samples_per_frame(self) -> int:
        return self.sample_rate // self.video_rate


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
    time_shift: PositiveFloat = 3.0
    audio_time_shift: PositiveFloat | None = None
    context_noise: float = 0.0
    video_context_dropout: float = 0.0
    context_audio: Literal["all", "stereo", "muted"] = "all"


class ModelSettings(BaseModel):
    encoder: EncoderConfig = EncoderConfig()
    model: WorldModelConfig
    objective: ObjectiveConfig = ObjectiveConfig()

    @classmethod
    def from_checkpoint(cls, checkpoint: Path) -> Self:
        return cls.model_validate_json((checkpoint.parent / "config.json").read_text())
