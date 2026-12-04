from json import dumps
from pathlib import Path
import torch
from beartype import beartype
from huggingface_hub import snapshot_download
from jaxtyping import Float32, jaxtyped
from safetensors.torch import load_model, save_file
from torch import Tensor, nn
from backend.schema import AmbulanceSample, ReplayMode, TurnBundle
from configs.schema import EncoderConfig
from models.encoders import JointEncoder
from stage2.models.real_turn import SteeringHead, TurnForecast, encode_audio_modes


class RecordedTurn:

    def __init__(
        self,
        bundle: Path,
        encoder: JointEncoder,
        normalizer: nn.ModuleDict,
        device: torch.device,
        checkpoint_encoder: EncoderConfig,
    ) -> None:
        self.settings = TurnBundle.model_validate_json(
            (bundle / "turn_config.json").read_text()
        )
        config = self.settings
        self.device, self.encoder, self.normalizer = device, encoder, normalizer
        self.replay_encoder_config = checkpoint_encoder.model_copy(
            update={"bfloat16": False}
        )
        self.actions = torch.tensor(config.action_degrees, device=device)
        if (
            config.sample_rate != checkpoint_encoder.sample_rate
            or config.image_size != checkpoint_encoder.image_size
        ):
            raise ValueError(
                "The recorded turn bundle requires the published SpeakUp encoder."
            )
        self.steering = {}
        for name in ("stereo", "mono", "muted"):
            head = (
                SteeringHead(config.video_width, config.audio_width, config.head_width)
                .to(device)
                .eval()
            )
            load_model(head, bundle / f"{name}.safetensors")
            self.steering[name] = head
        self.forecast = (
            TurnForecast(
                config.video_width,
                config.patch_grid,
                config.field_of_view_degrees,
                config.head_width,
            )
            .to(device)
            .eval()
        )
        load_model(self.forecast, bundle / "yaw-forecast.safetensors")

    @classmethod
    def from_hub(
        cls,
        encoder: JointEncoder,
        normalizer: nn.ModuleDict,
        device: torch.device,
        checkpoint_encoder: EncoderConfig,
    ) -> "RecordedTurn":
        path = Path(
            snapshot_download(
                AmbulanceSample().bundle_repo,
                allow_patterns=[
                    "turn_config.json",
                    "stereo.safetensors",
                    "mono.safetensors",
                    "muted.safetensors",
                    "yaw-forecast.safetensors",
                ],
            )
        )
        return cls(path, encoder, normalizer, device, checkpoint_encoder)

    @torch.inference_mode()
    @jaxtyped(typechecker=beartype)
    def predict(
        self,
        frame: Float32[Tensor, "1 3 size size"],
        ears: Float32[Tensor, "1 2 sample"],
    ) -> tuple[
        Float32[Tensor, "1 5"], Float32[Tensor, "1 5 3"], Float32[Tensor, "1 3 256 768"]
    ]:
        frame, ears = frame.to(self.device), ears.to(self.device)
        if (
            frame.shape[-1] != self.settings.image_size
            or ears.shape[-1] != self.settings.sample_rate
        ):
            raise ValueError(
                "The ambulance demo uses one frame and one second of stereo audio."
            )
        original_config = self.encoder.config
        self.encoder.config = self.replay_encoder_config
        try:
            patches = self.normalizer.video(
                self.encoder.encode_video(frame[:, None]).float()
            )[:, 0]
            waveform = torch.cat((ears, torch.zeros_like(ears)), dim=1)
            audio = encode_audio_modes(
                waveform, self.encoder, self.normalizer, self.device
            )
        finally:
            self.encoder.config = original_config

        video = patches.mean(dim=1)
        stereo, mono, muted, swapped = audio.unbind(dim=1)
        logits = torch.stack(
            (
                self.steering["stereo"](video, stereo),
                self.steering["muted"](video, muted),
                self.steering["mono"](video, mono),
                self.steering["stereo"](video, muted),
                self.steering["stereo"](video, swapped),
            ),
            dim=1,
        )
        yaws = self.actions[logits.argmax(dim=-1)]
        return yaws, logits, self.forecast(patches, self.actions)

    def save(self, frame: Tensor, ears: Tensor, output: Path) -> None:
        yaws, logits, candidates = self.predict(frame, ears)
        cutoff = AmbulanceSample().cutoff
        save_file(
            {
                "yaw_degrees": yaws.cpu(),
                "logits": logits.cpu(),
                "candidate_latents": candidates.cpu().contiguous(),
                "candidate_yaw_degrees": self.actions.cpu(),
            },
            output,
            metadata={
                "modes": dumps([mode.value for mode in ReplayMode]),
                "cutoff_seconds": str(cutoff),
                "replay_seconds": str(cutoff + self.settings.forecast_seconds),
            },
        )
