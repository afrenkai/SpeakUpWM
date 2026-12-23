"""Read inference clips on the model's video clock and align stereo samples to each window."""

from collections.abc import Iterator
from math import nextafter
from pathlib import Path
from torch import Tensor
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchcodec.transforms import Resize
from SpeakUp.models.schema import EncoderConfig


class ClipReader:
    """Read matched video and stereo windows from a path or an in-memory recording."""

    def __init__(self, source: Path | bytes, config: EncoderConfig) -> None:
        """
        Find the shared time range of both streams.

        @param: source - Media file path or encoded bytes. (Path | bytes)
        @param: config - Output resolution and audio and video rates. (EncoderConfig)

        Returns:
            None
        """
        self.config = config
        self.video = VideoDecoder(source, transforms=[Resize((config.image_size, config.image_size))])
        self.audio = AudioDecoder(source, sample_rate=config.sample_rate, num_channels=2)
        self.video_end = self.video.metadata.end_stream_seconds
        audio_duration = self.audio.metadata.duration_seconds
        audio_start = self.audio.metadata.begin_stream_seconds or 0.0
        self.begin = max(self.video.metadata.begin_stream_seconds or 0.0, audio_start)
        self.end = self.video_end if audio_duration is None else min(self.video_end, audio_start + audio_duration)

    def read(self, start: float, count: int, *, silent_steps: int = 0) -> tuple[Tensor, Tensor]:
        """
        Read a window starting at a timestamp in seconds and return a batch of one.

        Sample each image at the end of its frame interval. Audio starts at the requested timestamp and
        occupies the first two of four channels. Extra silent steps extend only the waveform.

        @param: start - Start time in seconds. (float)
        @param: count - Number of video frames to read. (int)
        @param: silent_steps - Extra frame intervals of silence appended to the waveform. (int)

        Returns:
            tuple[Tensor, Tensor] - RGB frames and four-channel audio, each with a leading batch axis.

        Raises:
            ValueError: If the offset, frame count or padding is invalid or the clip ends too early.
        """
        config = self.config
        end = start + count / config.video_rate
        if start < 0 or count < 1 or silent_steps < 0 or end > self.end:
            raise ValueError(f"Window [{start:.3f}, {end:.3f}] must fit in the {self.end:.3f}s clip.")
        times = [start + (frame + 1) / config.video_rate for frame in range(count)]
        times[-1] = min(times[-1], nextafter(self.video_end, 0.0))
        frames = self.video.get_frames_played_at(seconds=times).data
        target_samples = count * config.samples_per_frame
        stereo = self.audio.get_samples_played_in_range(
            start_seconds=start, stop_seconds=end if silent_steps else min(end + 0.1, self.end)
        ).data[:, :target_samples]
        waveform = stereo.new_zeros((1, 4, (count + silent_steps) * config.samples_per_frame))
        waveform[0, :2, : stereo.shape[-1]] = stereo
        return frames.unsqueeze(0), waveform

    def starts(self, start: float, stride: int) -> Iterator[float]:
        """
        Yield start times in seconds for complete windows, advancing by a stride in frames.

        @param: start - Initial offset in seconds. (float)
        @param: stride - Distance between openings in video frames. (int)

        Yields:
            float - Start time in seconds of each complete window.

        Raises:
            ValueError: If the stride is nonpositive or the start is negative.
        """
        if stride < 1 or start < 0:
            raise ValueError("Use a positive stride and a nonnegative start.")
        rate = self.config.video_rate
        ordinal = 0
        while start + (ordinal * stride + self.config.total_frames) / rate <= self.end:
            yield start + ordinal * stride / rate
            ordinal += 1
