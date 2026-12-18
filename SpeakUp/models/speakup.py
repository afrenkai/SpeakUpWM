import torch
from einops import repeat
from torch import Tensor, nn
from SpeakUp.configs.schema import EncoderConfig, ObjectiveConfig, WorldModelConfig
from SpeakUp.models.encoders import JointEncoder, LatentNormalization
from SpeakUp.models.world_model import FlowPredictor, flow_terms, sample


class SpeakUp(nn.Module):
    def __init__(self, encoder: dict, model: dict, objective: dict) -> None:
        super().__init__()
        self.encoder_config = EncoderConfig.model_validate(encoder)
        self.objective_config = ObjectiveConfig.model_validate(objective)
        config, settings = self.encoder_config, WorldModelConfig.model_validate(model)
        self.channels, self.context_steps = config.audio_channels, config.context_frames
        self.encoder = JointEncoder(config)
        self.predictor = FlowPredictor(config.video_dimension, config.audio_dimension, self.channels, settings)
        self.normalizer = LatentNormalization(config)
        scored = (torch.arange(self.channels) < 2).float()
        self.register_buffer("audio_mask", scored.repeat_interleave(config.audio_dimension), persistent=False)

    def train(self, mode: bool = True) -> "SpeakUp":
        super().train(mode)
        self.encoder.eval()
        return self

    def encode(self, frames: Tensor, waveform: Tensor) -> tuple[Tensor, Tensor]:
        return self.normalize(self.encoder.encode_video(frames), self.encoder.encode_audio(waveform))

    def normalize(self, video: Tensor, audio: Tensor) -> tuple[Tensor, Tensor]:
        return self.normalizer.video(video.float()), self.normalize_audio(audio)

    def normalize_audio(self, audio: Tensor) -> Tensor:
        return self.normalizer.normalize_audio(audio)

    def context_audio_mask(self) -> Tensor | None:
        match self.objective_config.context_audio:
            case "all":
                return None
            case "stereo":
                return self.audio_mask
            case "muted":
                return torch.zeros_like(self.audio_mask)

    def forward(self, video: Tensor, audio: Tensor, controls: Tensor | None = None) -> dict[str, Tensor]:
        dropout = self.objective_config.video_context_dropout
        if self.training and dropout > 0:
            dropped = torch.rand(video.shape[0], device=video.device) < dropout
            context = torch.arange(video.shape[1], device=video.device) < self.context_steps
            video = video * ~(dropped[:, None] & context[None, :])[:, :, None, None]
        loss, video_loss, audio_loss = flow_terms(
            self.predictor,
            video,
            audio,
            self.context_steps,
            self.objective_config.time_shift,
            self.objective_config.context_noise,
            self.audio_mask,
            controls,
            self.context_audio_mask(),
            self.objective_config.audio_time_shift,
        )
        return {"loss": loss, "video_flow_loss": video_loss.detach(), "audio_flow_loss": audio_loss.detach()}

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
        target = (
            self.encoder_config.total_frames - self.context_steps
            if target_controls is None
            else target_controls.shape[1]
        )
        mask = self.context_audio_mask()
        if mask is not None:
            context_audio = context_audio * mask
        context_video, context_audio = (
            repeat(tensor, "batch ... -> (batch future) ...", future=futures)
            for tensor in (context_video, context_audio)
        )
        target_controls, context_controls = (
            None if controls is None else repeat(controls, "batch ... -> (batch future) ...", future=futures)
            for controls in (target_controls, context_controls)
        )
        rows = batch * futures
        generator = torch.Generator(device=device).manual_seed(seed)
        video_noise = torch.randn((rows, target, *context_video.shape[2:]), generator=generator, device=device)
        audio_noise = torch.randn((rows, target, context_audio.shape[-1]), generator=generator, device=device)
        video, audio = sample(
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
