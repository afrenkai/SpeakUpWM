from pathlib import Path
from typing import Self
from safetensors.torch import load_model
from torch import Tensor
from transformers import PreTrainedModel
from transformers.utils import cached_file
from models.speakup import SpeakUp
from utils.hub_types import SpeakUpConfig


class SpeakUpModel(PreTrainedModel):
    """Expose the SpeakUp latent model through Transformers AutoModel."""

    config_class = SpeakUpConfig

    def __init__(self, config: SpeakUpConfig) -> None:
        super().__init__(config)
        self.speakup = SpeakUp(config.encoder, config.model, config.objective)
        self.encoder_config = self.speakup.encoder_config

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str | Path, *model_arguments: object, **settings: object
    ) -> Self:
        """Load SpeakUp weights from a Hub repository or a local export.

        Read model.safetensors into the world model and return it in evaluation mode.
        """
        location = str(pretrained_model_name_or_path)
        config = settings.get("config")
        model = cls(config if isinstance(config, SpeakUpConfig) else SpeakUpConfig.from_pretrained(location))
        weights = cached_file(location, "model.safetensors")
        assert weights is not None, f"no model.safetensors in {location}"
        load_model(model.speakup, weights)
        return model.eval()

    def encode(self, frames: Tensor, waveform: Tensor) -> tuple[Tensor, Tensor]:
        """Return normalized video and pooled audio latents for a full clip."""
        return self.speakup.encode(frames, waveform)

    def generate(
        self, context_video: Tensor, context_audio: Tensor, futures: int = 1, steps: int = 8, seed: int = 0
    ) -> tuple[Tensor, Tensor]:
        """Sample normalized future latents from the context portion of encode.

        Both results start with axes (batch, future, time). Video then has
        patch and feature axes. Audio ends with a packed channel and feature axis.
        """
        return self.speakup.generate(context_video, context_audio, futures, steps, seed)

    def forward(self, video: Tensor, audio: Tensor) -> dict[str, Tensor]:
        return self.speakup(video, audio)
