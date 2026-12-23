from pathlib import Path
import timm
import torch
from beartype import beartype
from einops import rearrange, reduce, repeat
from jaxtyping import Complex, Float, Float16, Shaped, jaxtyped
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional
from torchaudio.functional import melscale_fbanks, resample
from torchaudio.transforms import AmplitudeToDB, MelSpectrogram
from transformers import AutoFeatureExtractor, AutoModel
from SpeakUp.models.schema import EncoderConfig


@jaxtyped(typechecker=beartype)
def gcc_phat(cross: Complex[Tensor, "*batch frequency"], samples: int, lag: int) -> Float[Tensor, "*batch delay"]:
    """
    Return the phase correlation at each integer delay from -lag to +lag.

    Subtract lag from the peak index to get the delay in samples. With the encoder's channel order, a
    positive value means the right ear heard the sound later. Keeping the full curve preserves competing
    peaks.

    @param: cross - Complex cross-spectrum of the two channels. (Tensor)
    @param: samples - Original signal length for the inverse FFT. (int)
    @param: lag - Largest absolute delay in samples. (int)

    Returns:
        Tensor - Correlation values ordered from negative to positive delay, including zero.
    """
    # Discard magnitude so loud frequency bands cannot dominate the delay estimate.
    phat_norm = cross / cross.abs().clamp_min(1e-9)
    correlation = torch.fft.irfft(phat_norm, n=samples)
    # Circular correlation stores negative delays at the end, so negative indices wrap correctly.
    return correlation[..., torch.arange(-lag, lag + 1, device=cross.device)]


class ChannelNormalizer(nn.Module):
    """Standardize each feature using the mean and standard deviation stored with the model."""

    def __init__(self, dimension: int) -> None:
        """
        Initialize the statistics so normalization leaves features unchanged.

        @param: dimension - Number of features in the last axis. (int)

        Returns:
            None
        """
        super().__init__()
        self.register_buffer("mean", torch.zeros(dimension))
        self.register_buffer("standard_deviation", torch.ones(dimension))

    def forward(self, latents: Tensor) -> Tensor:
        """
        Standardize the last axis.

        @param: latents - Features whose last axis matches the stored statistics. (Tensor)

        Returns:
            Tensor - Standardized tensor with the original shape.
        """
        return (latents - self.mean) / self.standard_deviation


class LatentNormalization(nn.Module):
    """Convert raw encoder outputs to the feature scale used by the predictor.

    Video keeps a vector per patch. Audio starts with several slices per frame, each with its own
    statistics, and ends with one vector per channel per frame.
    """

    def __init__(self, config: EncoderConfig) -> None:
        """
        Keep stats per channel and audio slice.

        @param: config - Encoder dimensions and number of audio slices per frame. (EncoderConfig)

        Returns:
            None
        """
        super().__init__()
        self.channels, self.phases = config.audio_channels, config.audio_tokens_per_step
        self.video = ChannelNormalizer(config.video_dimension)
        self.audio = ChannelNormalizer(config.audio_dimension * self.channels * self.phases)

    def load_statistics(self, checkpoint: Path) -> None:
        """
        Restore only the normalizer buffers from the checkpoint's model.safetensors file.

        @param: checkpoint - Directory containing model.safetensors. (Path)

        Returns:
            None - The existing normalization buffers are updated in place.
        """
        with safe_open(checkpoint / "model.safetensors", framework="pt") as weights:
            self.load_state_dict({name: weights.get_tensor(f"normalizer.{name}") for name in self.state_dict()})

    @jaxtyped(typechecker=beartype)
    def normalize_video(self, video: Float[Tensor, "*batch patch feature"]) -> Float[Tensor, "*batch patch feature"]:
        """
        Normalize each patch in float32.

        @param: video - Patch features with the embedding dimension last. (Tensor)

        Returns:
            Tensor - Standardized patch vectors in float32.
        """
        return self.video(video.float())

    @jaxtyped(typechecker=beartype)
    def normalize_audio(self, packed: Float[Tensor, "*batch packed"]) -> Float[Tensor, "*batch feature"]:
        """
        Normalize first, then average audio slices within each frame.

        The last axis packs channel, slice and feature in that order. Each slice has its own statistics.
        Only the slice axis is averaged, leaving one vector per channel and video frame.

        @param: packed - Audio packed by channel, slice and feature. (Tensor)

        Returns:
            Tensor - One normalized vector per frame with the channel features concatenated.
        """
        return reduce(
            self.audio(packed.float()),
            "... (channel phase feature) -> ... (channel feature)",
            "mean",
            channel=self.channels,
            phase=self.phases,
        )

    def forward(self, video: Tensor, audio: Tensor) -> tuple[Tensor, Tensor]:
        """
        Return normalized video and audio.

        @param: video - Raw video patch features. (Tensor)
        @param: audio - Packed audio slices. (Tensor)

        Returns:
            tuple[Tensor, Tensor] - Normalized video and frame-aligned audio features.
        """
        return self.normalize_video(video), self.normalize_audio(audio)


class JointEncoder(nn.Module):
    """Encode video patches, sound at each ear and spatial cues with frozen backbones.

    The video rate sets the common time step. The audio path packs several shorter slices into each step
    before normalization.
    """

    def __init__(self, config: EncoderConfig) -> None:
        """
        Load the backbones and audio filters.

        @param: config - Backbone identifiers, selected layers and audio sampling settings.
            (EncoderConfig)

        Returns:
            None
        """
        super().__init__()
        self.config = config
        self.backbone = timm.create_model(
            config.video_model, pretrained=True, num_classes=0, img_size=config.image_size
        )
        statistics = self.backbone.pretrained_cfg
        self.register_buffer("image_mean", torch.tensor(statistics["mean"])[None, :, None, None], persistent=False)
        self.register_buffer("image_deviation", torch.tensor(statistics["std"])[None, :, None, None], persistent=False)
        processor = AutoFeatureExtractor.from_pretrained(config.audio_model, trust_remote_code=True)
        self.audio_model = AutoModel.from_pretrained(
            config.audio_model, trust_remote_code=True, use_safetensors=True, outputdim=None
        )
        self.spectrogram = MelSpectrogram(
            sample_rate=processor.sampling_rate,
            n_fft=processor.n_fft,
            win_length=processor.win_size,
            hop_length=processor.hop_size,
            f_min=processor.f_min,
            f_max=processor.f_max,
            n_mels=processor.feature_size,
            center=processor.center,
        )
        self.decibels = AmplitudeToDB(top_db=120)
        self.spectrogram.spectrogram.window = self.spectrogram.spectrogram.window.clone()
        self.frame_samples = config.samples_per_frame // config.audio_tokens_per_step
        self.lag_limit = round(config.maximum_interaural_delay * config.sample_rate)
        self.register_buffer("window", torch.hann_window(self.frame_samples), persistent=False)
        filters = melscale_fbanks(
            self.frame_samples // 2 + 1, 50.0, config.sample_rate / 2, config.spatial_mel_bands, config.sample_rate
        )
        self.register_buffer("mel_filters", filters, persistent=False)
        self.float().eval().requires_grad_(False)

    @torch.no_grad()
    @jaxtyped(typechecker=beartype)
    def encode_latents(
        self,
        frames: Shaped[Tensor, "batch frames channel height width"],
        waveform: Shaped[Tensor, "batch input_channel samples"],
    ) -> tuple[
        Float16[Tensor, "batch video_steps patch video_feature"], Float16[Tensor, "batch audio_steps audio_feature"]
    ]:
        """
        Return the unnormalized video and audio tensors in half precision.

        The waveform may include an extra interval of silence. The two outputs keep their own time
        lengths, so callers that need matching frames should slice both to the observation window.

        @param: frames - Batched RGB frames in time order. (Tensor)
        @param: waveform - Batched waveforms ordered left, right, up and front. (Tensor)

        Returns:
            tuple[Tensor, Tensor] - Half-precision patch features and packed audio slices before
            normalization.
        """
        with torch.autocast(frames.device.type, dtype=torch.bfloat16):
            return self.encode_video(frames).half(), self.encode_audio(waveform).half()

    @torch.no_grad()
    def encode_video(self, frames: Tensor) -> Tensor:
        """
        Average intermediate layer outputs at each patch location.

        The configuration numbers layers from one. Frames share an encoder batch during the forward pass,
        then regain separate batch and time axes.

        @param: frames - RGB bytes ordered by batch, frame, channel, height and width. (Tensor)

        Returns:
            Tensor - Features ordered by batch, frame, patch and embedding coordinate.
        """
        images = rearrange(frames.float() / 255, "batch time channel height width -> (batch time) channel height width")
        with torch.autocast(frames.device.type, dtype=torch.bfloat16, enabled=self.config.bfloat16):
            layers = self.backbone.forward_intermediates(
                (images - self.image_mean) / self.image_deviation,
                indices=[layer - 1 for layer in self.config.video_layers],
                norm=True,
                output_fmt="NLC",
                intermediates_only=True,
            )
            features = reduce(torch.stack(layers), "layer frame patch feature -> frame patch feature", "mean").float()
        return rearrange(features, "(batch time) patch feature -> batch time patch feature", batch=frames.shape[0])

    @torch.no_grad()
    def encode_audio(self, waveform: Tensor) -> Tensor:
        """
        Encode left, right, up and front channels into two sound vectors and a spatial vector per slice.

        Encode the opening separately so later audio cannot leak into its features. For stereo recordings,
        zero the up and front channels. Availability flags tell the predictor which spatial measurements
        were present.

        @param: waveform - Four channels per clip sampled at the configured audio rate. (Tensor)

        Returns:
            Tensor - Packed per-frame sound and spatial features before normalization.
        """
        config = self.config
        tokens = config.audio_tokens_per_step
        step_samples = config.samples_per_frame
        context_end = config.context_frames * step_samples
        steps = waveform.shape[-1] // step_samples - config.context_frames
        with torch.autocast(waveform.device.type, dtype=torch.bfloat16, enabled=config.bfloat16):
            parts = []
            # Encode the opening separately so a bidirectional audio encoder cannot use future sound as context.
            for end, kept in ((context_end, config.context_frames), (context_end + steps * step_samples, steps)):
                if kept == 0:
                    continue
                stereo = waveform[:, :2, :end].float().contiguous()
                with torch.autocast(waveform.device.type, enabled=False):
                    stereo = resample(stereo, config.sample_rate, config.semantic_sample_rate)
                mono = rearrange(stereo, "batch channel sample -> (batch channel) sample")
                spectrogram = self.decibels(self.spectrogram(mono)[:, None])[:, 0]
                features = self.audio_model(input_values=spectrogram).hidden_states
                features = repeat(
                    features, "mono native feature -> mono feature (native repeat)", repeat=config.audio_frame_repeat
                )
                parts.append(features.float()[..., -kept * tokens :])
            channels = rearrange(
                torch.cat(parts, dim=-1),
                "(batch channel) feature time -> batch channel feature time",
                channel=2,
            )
            with torch.autocast(waveform.device.type, enabled=False):
                frames = waveform.float().unfold(-1, self.frame_samples, self.frame_samples)
                spectrum = torch.fft.rfft(frames * self.window)
                left, right, up, front = spectrum.unbind(dim=1)
                # A peak at positive lag means the right channel trails the left under this conjugation order.
                cross = left.conj() * right
                delays = gcc_phat(cross, self.frame_samples, self.lag_limit)
                band_energy = spectrum[:, :2].abs().square() @ self.mel_filters
                level = 10 * torch.log10((band_energy[:, 1] + 1e-8) / (band_energy[:, 0] + 1e-8))
                # Adding cancels the lateral component. Subtracting recovers it for spatial intensity estimates.
                omni = (left + right) / 2
                axes = torch.stack((front, (left - right) / 2, up), dim=1)
                intensity = (omni.conj()[:, None] * axes).real @ self.mel_filters
                energy = ((omni.abs().square() + axes.abs().square().sum(dim=1)) / 2) @ self.mel_filters
                magnitude = torch.linalg.vector_norm(intensity, dim=1)
                direction = rearrange(
                    intensity / magnitude[:, None].clamp_min(1e-8),
                    "b component time band -> b time (component band)",
                )
                diffuseness = (1 - magnitude / energy.clamp_min(1e-8)).clamp(0.0, 1.0)
                available = torch.stack([axis.ne(0).any(dim=(1, 2)) for axis in (front, up)], dim=1).float()
                # Flags distinguish absent spatial channels from a measured direction with a zero component.
                flags = repeat(available, "batch flag -> batch time flag", time=delays.shape[1])
                spatial_cues = torch.cat((direction, diffuseness), dim=-1) * flags[..., :1]
                features = torch.cat((delays, level.clamp(-40, 40), spatial_cues, flags), dim=-1)
                spatial = rearrange(
                    functional.pad(features, (0, config.audio_dimension - features.shape[-1])),
                    "batch time feature -> batch feature time",
                )[..., : channels.shape[-1]]
            channels = torch.cat((channels, spatial[:, None]), dim=1)
            return rearrange(
                channels, "batch channel feature (time phase) -> batch time (channel phase feature)", phase=tokens
            )
