import json
from math import log
from pathlib import Path
from typing import Self
import torch
from beartype import beartype
from einops import repeat
from huggingface_hub import PyTorchModelHubMixin
from jaxtyping import Float, jaxtyped
from safetensors.torch import load_file, load_model
from torch import Tensor, nn
from torch.nn import functional
from SpeakUp.models.encoders import JointEncoder, LatentNormalization
from SpeakUp.models.schema import (
    EncoderConfig,
    ModelSettings,
    ObjectiveConfig,
    WorldModelConfig,
)
from SpeakUp.models.world_model import FlowPredictor, sample_flow


class SpeakUp(nn.Module, PyTorchModelHubMixin, library_name="speakup"):
    def __init__(
        self,
        encoder: dict[str, object],
        model: dict[str, object],
        objective: dict[str, object],
    ) -> None:
        super().__init__()
        self.encoder_config = EncoderConfig.model_validate(encoder)
        self.objective_config = ObjectiveConfig.model_validate(objective)
        config, settings = self.encoder_config, WorldModelConfig.model_validate(model)
        self.context_steps = config.context_frames
        self.encoder = JointEncoder(config)
        self.predictor = FlowPredictor(config.video_dimension, config.audio_dimension, config.audio_channels, settings)
        self.normalizer = LatentNormalization(config)
        self.stereo_width = 2 * config.audio_dimension
        mask = torch.arange(config.audio_channels * config.audio_dimension) < self.stereo_width
        self.register_buffer("audio_mask", mask.float(), persistent=False)

    @classmethod
    def from_config(cls, settings: ModelSettings) -> Self:
        return cls(settings.encoder.model_dump(), settings.model.model_dump(), settings.objective.model_dump())

    def load_control_base(self, checkpoint: Path) -> None:
        missing, unexpected = load_model(self, checkpoint / "model.safetensors", strict=False)
        required = {name for name in missing if not name.startswith("encoder.")}
        adapter = self.predictor.control_adapter.state_dict(prefix="predictor.control_adapter.")
        if required != adapter.keys() or unexpected:
            raise ValueError(f"Incompatible base checkpoint. Missing {sorted(required)}, unexpected {unexpected}.")

    @classmethod
    def from_stage2_checkpoint(cls, directory: Path, checkpoint: Path | None = None) -> Self:
        weights = directory / "model.safetensors"
        if weights.is_file():
            config = directory / "config.json"
            settings = (
                ModelSettings.model_validate_json(config.read_text())
                if config.is_file()
                else ModelSettings.from_checkpoint(directory)
            )
            model = cls.from_config(settings)
            load_model(model, weights)
            return model.eval()

        model = cls.from_config(ModelSettings.model_validate_json((directory / "config.json").read_text()))
        if checkpoint is None:
            checkpoint = Path(json.loads((directory / "finetune.json").read_text())["checkpoint"])
        model.load_control_base(checkpoint)
        model.load_control_adapter(directory)
        return model.eval()

    @torch.no_grad()
    def load_control_adapter(self, directory: Path) -> None:
        adapter_weights = directory / "stage2.safetensors"
        if adapter_weights.is_file():
            updates = load_file(adapter_weights)
            adapter = self.predictor.control_adapter
            projection = self.predictor.diffusion_head.video_output.output_projection
            expected = adapter.state_dict(prefix="predictor.control_adapter.")
            expected.update(projection.state_dict(prefix="predictor.diffusion_head.video_output.output_projection."))
            projections = self.predictor.attention_projections()
            if any(key.endswith(".down.weight") for key in updates):
                for name, layer in projections.items():
                    down = updates.pop(f"{name}.down.weight")
                    up = updates.pop(f"{name}.up.weight")
                    layer.weight.addmm_(up.to(layer.weight), down.to(layer.weight))
            if updates.keys() != expected.keys():
                raise ValueError(f"Unexpected Stage 2 parameters in {adapter_weights}: {sorted(updates)}")
            self.load_state_dict(updates, strict=False)
        else:
            load_model(self.predictor.control_adapter, directory / "control-adapter.safetensors")

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        self.encoder.eval()
        return self

    def encode(self, frames: Tensor, waveform: Tensor) -> tuple[Tensor, Tensor]:
        return self.normalizer(self.encoder.encode_video(frames), self.encoder.encode_audio(waveform))

    def mask_context_audio(self, audio: Tensor) -> Tensor:
        match self.objective_config.context_audio:
            case "stereo":
                return audio * self.audio_mask
            case "muted":
                return torch.zeros_like(audio)
            case "all":
                return audio

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        video: Float[Tensor, "batch time patch feature"],
        audio: Float[Tensor, "batch time sound"],
        controls: Float[Tensor, "batch time axis"] | None = None,
    ) -> dict[str, Tensor]:
        objective, boundary = self.objective_config, self.context_steps
        video, audio = video.detach().float(), audio.detach().float()
        past_video, past_audio = video[:, :boundary], audio[:, :boundary]
        if self.training and objective.video_context_dropout:
            keep = torch.rand(len(video), device=video.device) >= objective.video_context_dropout
            past_video = past_video * keep[:, None, None, None]
        target_video = video[:, boundary:] - past_video[:, -1:]
        target_audio = audio[:, boundary:]

        video_time = (torch.randn(len(video), device=video.device) - log(objective.time_shift)).sigmoid()
        audio_time = video_time
        if objective.audio_time_shift is not None:
            audio_time = (torch.randn(len(audio), device=audio.device) - log(objective.audio_time_shift)).sigmoid()
        video_noise, audio_noise = torch.randn_like(target_video), torch.randn_like(target_audio)
        noisy_video = torch.lerp(video_noise, target_video, video_time[:, None, None, None])
        noisy_audio = torch.lerp(audio_noise, target_audio, audio_time[:, None, None])

        context_noise = None
        if objective.context_noise > 0:
            context_noise = objective.context_noise * torch.rand(len(video), device=video.device)
            past_video = torch.lerp(past_video, torch.randn_like(past_video), context_noise[:, None, None, None])
            past_audio = torch.lerp(past_audio, torch.randn_like(past_audio), context_noise[:, None, None])

        video_velocity, audio_velocity = self.predictor(
            noisy_video,
            noisy_audio,
            video_time,
            past_video,
            self.mask_context_audio(past_audio),
            context_noise,
            target_controls=None if controls is None else controls[:, boundary:],
            context_controls=None if controls is None else controls[:, :boundary],
            audio_time=audio_time,
        )
        video_loss = functional.mse_loss(video_velocity.float(), target_video - video_noise)
        stereo = audio_velocity[..., : self.stereo_width].float()
        audio_loss = functional.mse_loss(stereo, (target_audio - audio_noise)[..., : self.stereo_width])
        return {
            "loss": video_loss + audio_loss,
            "video_flow_loss": video_loss.detach(),
            "audio_flow_loss": audio_loss.detach(),
        }

    @torch.no_grad()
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
        batch, device = context_video.shape[0], context_video.device
        horizon = (
            self.encoder_config.total_frames - self.context_steps
            if target_controls is None
            else target_controls.shape[1]
        )
        context_audio = self.mask_context_audio(context_audio)
        if futures != 1:
            context_video, context_audio, context_controls, target_controls = (
                None if values is None else repeat(values, "batch ... -> (batch future) ...", future=futures)
                for values in (context_video, context_audio, context_controls, target_controls)
            )
        rows = batch * futures
        generator = torch.Generator(device=device).manual_seed(seed)
        video_noise = torch.randn((rows, horizon, *context_video.shape[2:]), generator=generator, device=device)
        audio_noise = torch.randn((rows, horizon, context_audio.shape[-1]), generator=generator, device=device)
        video, audio = sample_flow(
            self.predictor,
            video_noise,
            audio_noise,
            context_video,
            context_audio,
            steps,
            self.objective_config.time_shift,
            target_controls,
            context_controls,
            self.objective_config.audio_time_shift,
        )
        return video.unflatten(0, (batch, futures)), audio.unflatten(0, (batch, futures))
