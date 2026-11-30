import torch
from einops import reduce, repeat
from torch import Tensor, nn
from configs.schema import EncoderConfig, ObjectiveConfig, WorldModelConfig
from models.encoders import JointEncoder
from models.flow import flow_terms, sample
from models.world_model import FlowPredictor


class ChannelNormalizer(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dimension))
        self.register_buffer("standard_deviation", torch.ones(dimension))

    def forward(self, latents: Tensor) -> Tensor:
        return (latents - self.mean) / self.standard_deviation


class SpeakUp(nn.Module):
    """Train and sample an audio-visual world model in normalized latent space."""

    def __init__(self, encoder: dict, model: dict, objective: dict) -> None:
        super().__init__()
        self.encoder_config = EncoderConfig.model_validate(encoder)
        self.objective_config = ObjectiveConfig.model_validate(objective)
        config, settings = self.encoder_config, WorldModelConfig.model_validate(model)
        self.channels, self.phases, self.context_steps = (
            config.audio_channels,
            config.audio_tokens_per_step,
            config.context_frames,
        )
        self.encoder = JointEncoder(config)
        self.predictor = FlowPredictor(config.video_dimension, config.audio_dimension, self.channels, settings)
        self.normalizer = nn.ModuleDict(
            {
                "video": ChannelNormalizer(config.video_dimension),
                "audio": ChannelNormalizer(config.audio_dimension * self.channels * self.phases),
            }
        )
        # Score the two semantic channels. Keep the spatial channel in the joint model state.
        scored = (torch.arange(self.channels) < 2).float()
        self.register_buffer("audio_mask", scored.repeat_interleave(config.audio_dimension), persistent=False)

    def train(self, mode: bool = True) -> "SpeakUp":
        super().train(mode)
        self.encoder.eval()
        return self

    def encode(self, frames: Tensor, waveform: Tensor) -> tuple[Tensor, Tensor]:
        """Encode a full clip into normalized video and pooled audio latents.

        Use the frame and waveform layouts required by JointEncoder.
        Each video frame shares one time step with its audio features.
        """
        return self.normalize(self.encoder.encode_video(frames), self.encoder.encode_audio(waveform))

    def normalize(self, video: Tensor, audio: Tensor) -> tuple[Tensor, Tensor]:
        """Normalize raw encoder features and average the audio phases.

        Audio enters with shape (batch, time, channel * phase * feature).
        It leaves with shape (batch, time, channel * feature), in channel order.
        """
        audio = self.normalizer.audio(audio.float())
        pooled = reduce(
            audio,
            "... (channel phase feature) -> ... (channel feature)",
            "mean",
            channel=self.channels,
            phase=self.phases,
        )
        return self.normalizer.video(video.float()), pooled

    def forward(self, video: Tensor, audio: Tensor) -> dict[str, Tensor]:
        """Score the future portion of a normalized audio-visual clip.

        The first configured context steps provide the history.
        Only the combined loss retains gradients.
        """
        dropout = self.objective_config.video_context_dropout
        if self.training and dropout > 0:
            # Drop the entire video history for selected clips. This also sets the video reference to zero.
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
        )
        return {"loss": loss, "video_flow_loss": video_loss.detach(), "audio_flow_loss": audio_loss.detach()}

    @torch.no_grad()
    def generate(
        self, context_video: Tensor, context_audio: Tensor, futures: int = 1, steps: int = 8, seed: int = 0
    ) -> tuple[Tensor, Tensor]:
        """Sample normalized audio-visual futures from an encoded context.

        Use the first configured context steps from encode. The seed controls
        the initial noise draws, and steps sets the number of Euler updates.
        Both results start with axes (batch, future, time). Video then has
        axes (patch, feature). Audio has a packed (channel * feature) axis.
        """
        batch, device = context_video.shape[0], context_video.device
        target = self.encoder_config.total_frames - self.context_steps
        context_video, context_audio = (
            repeat(tensor, "batch ... -> (batch future) ...", future=futures)
            for tensor in (context_video, context_audio)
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
        )
        return video.unflatten(0, (batch, futures)), audio.unflatten(0, (batch, futures))
