from collections.abc import Iterator
from math import nextafter
from pathlib import Path
from torch import Tensor
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchcodec.transforms import Resize
from SpeakUp.configs.schema import EncoderConfig


class ClipReader:
    def __init__(self, path: Path, config: EncoderConfig) -> None:
        self.config = config
        self.video = VideoDecoder(str(path), transforms=[Resize((config.image_size, config.image_size))])
        self.audio = AudioDecoder(str(path), sample_rate=config.sample_rate, num_channels=2)
        self.video_end = self.video.metadata.end_stream_seconds
        audio_duration = self.audio.metadata.duration_seconds
        audio_start = self.audio.metadata.begin_stream_seconds or 0.0
        self.begin = max(self.video.metadata.begin_stream_seconds or 0.0, audio_start)
        self.end = self.video_end if audio_duration is None else min(self.video_end, audio_start + audio_duration)

    def read(self, start: float, count: int, *, silent_steps: int = 0) -> tuple[Tensor, Tensor]:
        config = self.config
        end = start + count / config.video_rate
        if start < 0 or count < 1 or silent_steps < 0 or end > self.end:
            raise ValueError(f"Window [{start:.3f}, {end:.3f}] must fit in the {self.end:.3f}s clip.")
        times = [start + (frame + 1) / config.video_rate for frame in range(count)]
        times[-1] = min(times[-1], nextafter(self.video_end, 0.0))
        frames = self.video.get_frames_played_at(seconds=times).data
        target_samples = count * (config.sample_rate // config.video_rate)
        stereo = self.audio.get_samples_played_in_range(
            start_seconds=start, stop_seconds=end if silent_steps else min(end + 0.1, self.end)
        ).data[:, :target_samples]
        waveform = stereo.new_zeros((1, 4, target_samples + silent_steps * (config.sample_rate // config.video_rate)))
        waveform[0, :2, : stereo.shape[-1]] = stereo
        return frames.unsqueeze(0), waveform

    def starts(self, start: float, stride: int) -> Iterator[float]:
        if stride < 1 or start < 0:
            raise ValueError("Use a positive stride and a nonnegative start.")
        rate = self.config.video_rate
        ordinal = 0
        while start + (ordinal * stride + self.config.total_frames) / rate <= self.end:
            yield start + ordinal * stride / rate
            ordinal += 1


def read_clip(path: Path, start: float, config: EncoderConfig) -> tuple[Tensor, Tensor]:
    return ClipReader(path, config).read(start, config.total_frames)
