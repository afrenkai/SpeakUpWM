from pathlib import Path
from transformers import PretrainedConfig, PreTrainedModel
from SpeakUp.models.schema import EncoderConfig, WorldModelConfig
from SpeakUp.models.speakup import SpeakUp


class SpeakUpConfig(PretrainedConfig):
    model_type = "speakup"

    def resize(self, image_size: int) -> EncoderConfig:
        original = EncoderConfig.model_validate(self.encoder)
        grid = WorldModelConfig.model_validate(self.model).grid_for_image_size(original, image_size)
        self.encoder = {**self.encoder, "image_size": image_size}
        self.model = {**self.model, "spatial_grid": grid}
        return original


class SpeakUpModel(PreTrainedModel):
    config_class = SpeakUpConfig

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str | Path, *, config: SpeakUpConfig, **options: object
    ) -> SpeakUp:
        download = {
            key: options[key]
            for key in ("cache_dir", "force_download", "local_files_only", "revision", "token")
            if key in options
        }
        return SpeakUp.from_pretrained(
            pretrained_model_name_or_path,
            encoder=config.encoder,
            model=config.model,
            objective=config.objective,
            strict=True,
            **download,
        )
