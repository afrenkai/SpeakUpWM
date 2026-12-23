from pathlib import Path
import torch
from beartype import beartype
from huggingface_hub import snapshot_download
from jaxtyping import Float32, UInt8, jaxtyped
from torch import Tensor
from torch.nn.functional import interpolate
from Demo.backend.schema import ForecastMode
from SpeakUp.models.speakup import SpeakUp
from SpeakUp.stage3.models.turn import TurnActor, preview_turns


def forecast_snapshot(model_path: str, revision: str | None) -> Path:
    """Fetch just the config and weights."""
    return Path(snapshot_download(model_path, revision=revision, allow_patterns=["config.json", "model.safetensors"]))


class LivePolicy:
    """Use the world model to preview candidate turns for the trained actor."""

    def __init__(self, directory: Path, world: Path, device: torch.device) -> None:
        """
        Load both models and check the control layout.

        Raises:
            ValueError: If the actor and world model use different control layouts.
        """
        self.model = SpeakUp.from_stage2_checkpoint(world).requires_grad_(False).to(device)
        actor, self.settings = TurnActor.from_checkpoint(directory / "model.safetensors", self.model.encoder_config)
        if self.settings.fit.recorded_controls != self.model.predictor.control_settings:
            raise ValueError("The policy and world model have different control layouts.")
        self.actor = actor.requires_grad_(False).to(device)
        self.device = device

    @torch.inference_mode()
    @jaxtyped(typechecker=beartype)
    def predict(
        self,
        frames: UInt8[Tensor, "1 time 3 height width"],
        waveform: Float32[Tensor, "1 4 samples"],
        seed: int,
        compare: bool,
    ) -> dict[str, Tensor]:
        """
        Choose a turn for each audio condition using the same random seed.

        @param: frames - RGB frames for one opening. (Tensor)
        @param: waveform - Four-channel audio covering the opening. (Tensor)
        @param: seed - Noise seed shared across audio conditions. (int)
        @param: compare - Whether to repeat the prediction with muted audio. (bool)

        Returns:
            dict[str, Tensor] - Turn angles and signed action codes keyed by audio condition.
        """
        config = self.model.encoder_config
        size = (config.image_size, config.image_size)
        pixels = frames.to(self.device)
        if pixels.shape[-2:] != size:
            resized = interpolate(pixels[0].float(), size, mode="bilinear", align_corners=False, antialias=True)
            pixels = resized.round().clamp(0, 255).to(torch.uint8)[None]
        samples = config.context_frames * config.samples_per_frame
        sound = waveform[..., :samples].to(self.device)
        video, audio = self.model.normalizer(*self.model.encoder.encode_latents(pixels, sound))
        conditions = {ForecastMode.stereo: audio}
        if compare:
            conditions[ForecastMode.muted] = torch.zeros_like(audio)
        result = {}
        for mode, observation in conditions.items():
            generator = torch.Generator(device=self.device).manual_seed(seed)
            previews = preview_turns(self.model, video, observation, self.settings, generator)
            turn = self.actor(video, observation, previews).tanh() * self.settings.data.training_turn_degrees[1]
            result[f"{mode}_turn_degrees"] = turn.squeeze(0)
            result[f"{mode}_action"] = turn.squeeze(0).sign().long()
        return result
