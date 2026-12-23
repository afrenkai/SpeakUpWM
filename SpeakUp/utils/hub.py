"""Load exported SpeakUp models through the Transformers configuration and model APIs."""

from pathlib import Path
from transformers import PretrainedConfig, PreTrainedModel
from SpeakUp.models.schema import EncoderConfig, WorldModelConfig
from SpeakUp.models.speakup import SpeakUp


class SpeakUpConfig(PretrainedConfig):
    """SpeakUp settings for the Hub."""

    model_type = "speakup"

    def resize(self, image_size: int) -> EncoderConfig:
        """
        Update the image size and patch grid together and return the previous encoder settings.

        @param: image_size - Requested image side in pixels. (int)

        Returns:
            EncoderConfig - Encoder configuration before resizing.

        Raises:
            ValueError: If the requested size is incompatible with the patch grid.
        """
        original = EncoderConfig.model_validate(self.encoder)
        grid = WorldModelConfig.model_validate(self.model).grid_for_image_size(original, image_size)
        self.encoder = {**self.encoder, "image_size": image_size}
        self.model = {**self.model, "spatial_grid": grid}
        return original


class SpeakUpModel(PreTrainedModel):
    """AutoModel entry point."""

    config_class = SpeakUpConfig

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str | Path, *, config: SpeakUpConfig, **options: object
    ) -> SpeakUp:
        """
        Load SpeakUp from a local directory or Hub repo.

        @param: pretrained_model_name_or_path - Local model directory or Hub identifier. (str | Path)
        @param: config - Architecture and objective for the checkpoint. (SpeakUpConfig)
        @param: options - Download settings such as revision, cache location and token. (object)

        Returns:
            SpeakUp - SpeakUp model loaded with strict weight matching.
        """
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
