import timm
import torch
from einops import rearrange, reduce, repeat
from torch import Tensor, nn
from torch.nn import functional
from torchaudio.functional import melscale_fbanks, resample
from torchaudio.transforms import AmplitudeToDB, MelSpectrogram
from transformers import AutoFeatureExtractor, AutoModel
from configs.schema import EncoderConfig


class JointEncoder(nn.Module):
    """Encode synchronized clips with frozen video and audio models.

    Return one video patch grid and one packed audio vector per video step.
    SpeakUp normalizes these features and pools the audio phases.
    """

    def __init__(self, config: EncoderConfig) -> None:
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
        self.frame_samples = config.sample_rate // (config.video_rate * config.audio_tokens_per_step)
        self.lag_limit = round(config.maximum_interaural_delay * config.sample_rate)
        self.register_buffer("window", torch.hann_window(self.frame_samples), persistent=False)
        filters = melscale_fbanks(
            self.frame_samples // 2 + 1, 50.0, config.sample_rate / 2, config.spatial_mel_bands, config.sample_rate
        )
        self.register_buffer("mel_filters", filters, persistent=False)
        self.float().eval().requires_grad_(False)

    @torch.no_grad()
    def encode_video(self, frames: Tensor) -> Tensor:
        """Average DINOv3 patch features across the configured layers.

        Pass RGB values in the range 0 to 255 with shape
        (batch, time, channel, height, width). The result has shape
        (batch, time, patch, feature).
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
        """Encode left, right, and spatial audio at the video frame rate.

        Pass audio at the configured sample rate with shape (batch, 4, sample).
        The waveform channels are left, right, up, and front, in that order.
        For stereo, use zeros for up and front.
        Include the full context and at least one future step.
        The result has shape (batch, time, channel * phase * feature).
        """
        config = self.config
        tokens = config.audio_tokens_per_step
        step_samples = config.sample_rate // config.video_rate
        context_end = config.context_frames * step_samples
        steps = waveform.shape[-1] // step_samples - config.context_frames
        with torch.autocast(waveform.device.type, dtype=torch.bfloat16, enabled=config.bfloat16):
            parts = []
            # Encode the semantic context separately so its features cannot use future audio.
            # Encode the full clip for the target features so they can use context audio.
            for end, kept in ((context_end, config.context_frames), (context_end + steps * step_samples, steps)):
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
                spectrum = rearrange(
                    torch.stft(
                        rearrange(waveform.float(), "batch channel sample -> (batch channel) sample"),
                        self.frame_samples,
                        hop_length=self.frame_samples,
                        window=self.window,
                        center=False,
                        return_complex=True,
                    ),
                    "(batch channel) frequency time -> batch channel time frequency",
                    batch=waveform.shape[0],
                )

                # Normalize the cross-spectrum before the inverse FFT to estimate delay from phase.
                cross = spectrum[:, 1] * spectrum[:, 0].conj()
                correlation = torch.fft.irfft(cross / cross.abs().clamp_min(1e-8), n=self.frame_samples, dim=-1)
                lag = self.lag_limit
                # Negative lags occupy the end of the circular correlation.
                delays = torch.cat((correlation[..., -lag:], correlation[..., : lag + 1]), dim=-1)
                band_energy = spectrum.abs().square() @ self.mel_filters
                level = 10 * torch.log10((band_energy[:, 1] + 1e-8) / (band_energy[:, 0] + 1e-8))
                # Recover the omnidirectional signal and the front, left, and up axes.
                omni = (spectrum[:, 0] + spectrum[:, 1]) / 2
                axes = torch.stack((spectrum[:, 3], (spectrum[:, 0] - spectrum[:, 1]) / 2, spectrum[:, 2]), dim=1)
                intensity = (omni.conj()[:, None] * axes).real @ self.mel_filters
                energy = ((omni.abs().square() + axes.abs().square().sum(dim=1)) / 2) @ self.mel_filters
                magnitude = intensity.square().sum(dim=1).sqrt()
                direction = rearrange(
                    intensity / magnitude[:, None].clamp_min(1e-8),
                    "b component time band -> b time (component band)",
                )
                # A smaller ratio of directional intensity to total energy gives higher diffuseness.
                diffuseness = (1 - magnitude / energy.clamp_min(1e-8)).clamp(0.0, 1.0)
                present = (spectrum[:, 3].abs().square().sum(dim=(1, 2)) > 0).float()
                elevation = (spectrum[:, 2].abs().square().sum(dim=(1, 2)) > 0).float()
                flags = repeat(
                    torch.stack((present, elevation), dim=-1), "batch flag -> batch time flag", time=delays.shape[1]
                )
                features = torch.cat(
                    (
                        delays,
                        level.clamp(-40.0, 40.0),
                        direction * flags[..., :1],
                        diffuseness * flags[..., :1],
                        flags,
                    ),
                    dim=-1,
                )
                spatial = rearrange(
                    functional.pad(features, (0, config.audio_dimension - features.shape[-1])),
                    "batch time feature -> batch feature time",
                )[..., : channels.shape[-1]]
            channels = torch.cat((channels, spatial[:, None]), dim=1)
            return rearrange(
                channels, "batch channel feature (time phase) -> batch time (channel phase feature)", phase=tokens
            )
