from pathlib import Path
from typing import Self
from safetensors.torch import load_file, load_model
from torch import Tensor
from transformers import PreTrainedModel
from transformers.utils import cached_file
from SpeakUp.configs.schema import PretrainConfig
from SpeakUp.models.speakup import SpeakUp
from SpeakUp.utils.hub_types import SpeakUpConfig


def load_control_model(checkpoint: Path, config: PretrainConfig) -> SpeakUp:
    model = SpeakUp(config.encoder.model_dump(), config.model.model_dump(), config.objective.model_dump())
    missing, unexpected = load_model(model, checkpoint / "model.safetensors", strict=False)
    missing_predictor_state = {name for name in missing if not name.startswith("encoder.")}
    adapter_parameters = {"predictor.control_adapter.weight", "predictor.control_adapter.bias"}
    if missing_predictor_state != adapter_parameters or unexpected:
        raise ValueError(
            f"Expected missing control adapter weights. Missing {sorted(missing_predictor_state)}. "
            f"Unexpected {unexpected}."
        )
    return model


def load_stage2_model(checkpoint: Path, stage2: Path) -> SpeakUp:
    settings = PretrainConfig.model_validate_json((stage2 / "config.json").read_text())
    model = load_control_model(checkpoint, settings)
    model.load_state_dict(load_file(stage2 / "stage2.safetensors"), strict=False)
    return model.eval()


class SpeakUpModel(PreTrainedModel):
    config_class = SpeakUpConfig

    def __init__(self, config: SpeakUpConfig) -> None:
        super().__init__(config)
        self.speakup = SpeakUp(config.encoder, config.model, config.objective)
        self.encoder_config = self.speakup.encoder_config

    @classmethod
    def from_training_checkpoint(cls, checkpoint: Path) -> Self:
        settings = PretrainConfig.from_checkpoint(checkpoint)
        model = cls(
            SpeakUpConfig(
                encoder=settings.encoder.model_dump(),
                model=settings.model.model_dump(),
                objective=settings.objective.model_dump(),
            )
        )
        missing, unexpected = load_model(model.speakup, checkpoint / "model.safetensors", strict=False)
        essential = sorted(name for name in missing if not name.startswith("encoder."))
        if essential or unexpected:
            raise ValueError(f"The training checkpoint has missing keys {essential} and unexpected keys {unexpected}.")
        return model.eval()

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str | Path, *model_arguments: object, **settings: object
    ) -> Self:
        location = str(pretrained_model_name_or_path)
        download = {
            key: value
            for key, value in settings.items()
            if key in {"cache_dir", "force_download", "local_files_only", "revision", "subfolder", "token"}
        }
        config = settings.get("config")
        model = cls(
            config if isinstance(config, SpeakUpConfig) else SpeakUpConfig.from_pretrained(location, **download)
        )
        weights = cached_file(location, "model.safetensors", **download)
        assert weights is not None, f"no model.safetensors in {location}"
        load_model(model.speakup, weights)
        return model.eval()

    def encode(self, frames: Tensor, waveform: Tensor) -> tuple[Tensor, Tensor]:
        return self.speakup.encode(frames, waveform)

    def generate(
        self,
        context_video: Tensor,
        context_audio: Tensor,
        futures: int = 1,
        steps: int = 8,
        seed: int = 0,
        *,
        target_controls: Tensor | None = None,
        context_controls: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        return self.speakup.generate(
            context_video,
            context_audio,
            futures,
            steps,
            seed,
            target_controls=target_controls,
            context_controls=context_controls,
        )

    def forward(self, video: Tensor, audio: Tensor, controls: Tensor | None = None) -> dict[str, Tensor]:
        return self.speakup(video, audio, controls)
