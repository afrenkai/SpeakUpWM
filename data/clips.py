from dataclasses import dataclass
import fsspec
import numpy as np
import pandas
import pyarrow.parquet
import torch
from torch import Tensor
from torch.utils.data import Dataset
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchcodec.transforms import Resize
from configs.schema import DatasetConfig, EncoderConfig, SourceConfig


@dataclass(frozen=True)
class AVExample:
    """Locate one recording and its optional external audio.

    A media span gives the byte offset and byte count within a shard.
    """

    media_path: str
    dataset: str
    audio_path: str | None = None
    ambisonic_path: str | None = None
    media_span: tuple[int, int] | None = None


def key_examples(name: str, source: SourceConfig, keys: list[str]) -> list[AVExample]:
    """Resolve recording keys into media locations in the given order."""
    if source.samples is not None:
        columns = ["media_id", "shard_path", "mp4_offset", "mp4_size"]
        with fsspec.open(source.samples, "rb") as handle:
            table = pyarrow.parquet.read_table(handle, columns=columns).to_pandas().set_index("media_id")
        return [
            AVExample(f"{source.root}/{row.shard_path}", name, media_span=(row.mp4_offset, row.mp4_size))
            for row in table.loc[keys].itertuples()
        ]
    assert source.media is not None, f"{name} needs either a media template or a samples index"
    return [
        AVExample(
            source.media.format(key=key),
            name,
            None if source.audio is None else source.audio.format(key=key),
            None if source.ambisonic is None else source.ambisonic.format(key=key),
        )
        for key in keys
    ]


class ClipDataset(Dataset):
    """Sample synchronized clips with a repeatable random sequence per index."""

    def __init__(self, examples: list[AVExample], config: DatasetConfig, encoder: EncoderConfig) -> None:
        self.config, self.encoder, self.examples = config, encoder, examples
        self.frames = encoder.total_frames

    def __len__(self) -> int:
        return self.config.clips

    def open(self, example: AVExample) -> tuple[VideoDecoder, AudioDecoder, float, float]:
        """Return decoders and the start and end of their shared time range in seconds."""
        media = example.media_path
        if example.media_span is not None:
            offset, size = example.media_span
            with fsspec.open(media, "rb") as handle:
                handle.seek(offset)
                media = handle.read(size)
        rate = self.encoder.sample_rate
        video = VideoDecoder(media, seek_mode="approximate", transforms=[Resize((self.encoder.image_size,) * 2)])
        if example.ambisonic_path:
            audio = AudioDecoder(example.ambisonic_path, sample_rate=rate)
        else:
            audio = AudioDecoder(example.audio_path or media, sample_rate=rate, num_channels=2)
        audio_begin = float(audio.metadata.begin_stream_seconds or 0.0)
        video_begin = float(video.metadata.begin_stream_seconds or 0.0)
        audio_end = audio_begin + float(audio.metadata.duration_seconds or 0.0)
        video_end = float(
            video.metadata.end_stream_seconds or video_begin + float(video.metadata.duration_seconds or 0.0)
        )
        return video, audio, max(audio_begin, video_begin), min(audio_end, video_end)

    def sample(
        self,
        example: AVExample,
        generator: torch.Generator,
        start: float | None = None,
        frames: int | None = None,
        anchored: bool = False,
    ) -> dict[str, Tensor] | None:
        """Decode a clip from the overlap of the audio and video streams.

        Start is in seconds. With anchored enabled, measure it from the first
        shared timestamp. With no start, choose one at random.
        Return None if decoding fails or the shared time range is too short.
        Return waveform channels in left, right, up, front order.
        """
        frames, rate = frames or self.frames, self.encoder.video_rate
        duration, margin = frames / rate, 1 / rate
        samples = round(duration * self.encoder.sample_rate)
        try:
            video, audio, begin, end = self.open(example)
            if end - begin < duration + margin:
                return None
            if start is None:
                start = begin + float(torch.rand(1, generator=generator)) * (end - begin - duration - margin)
            elif anchored:
                start = begin + start
            if start < begin or start + duration + margin > end:
                return None
            # Match each audio step to the video frame at the end of that step.
            pixels = video.get_frames_played_at(seconds=[start + (frame + 1) / rate for frame in range(frames)]).data
            waveform = audio.get_samples_played_in_range(
                start_seconds=start, stop_seconds=start + duration + margin
            ).data
        except (RuntimeError, ValueError, IndexError):
            return None
        if waveform.shape[-1] < samples:
            return None
        waveform = waveform[:, :samples]
        if waveform.shape[0] == 4:
            # Form the left and right inputs from the omni and lateral components.
            omni, left, up, front = waveform
            waveform = torch.stack((omni + left, omni - left, up, front))
        else:
            waveform = torch.cat((waveform, waveform.new_zeros(2, samples)))
        if float(torch.rand(1, generator=generator)) < self.config.mirror_probability:
            # Swap left and right when the image flips. Keep the up and front channels.
            pixels = pixels.flip(-1)
            waveform = waveform[[1, 0, *range(2, waveform.shape[0])]]
        return {"frames": pixels, "waveform": waveform}

    def duration(self, example: AVExample) -> float:
        try:
            opened = self.open(example)
        except (RuntimeError, ValueError, IndexError):
            return -1.0
        return opened[3] - opened[2]

    def generator(self, index: int) -> torch.Generator:
        return torch.Generator().manual_seed(self.config.seed * 1_000_067 + index)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        generator = self.generator(index)
        for attempt in range(self.config.attempts):
            example = self.examples[int(torch.randint(len(self.examples), (1,), generator=generator))]
            sample = self.sample(example, generator)
            if sample is not None:
                return sample
        raise RuntimeError(f"No readable clip after {self.config.attempts} examples")


class TrainingSegmentDataset(ClipDataset):
    """Decode adjacent training windows from one recording segment.

    Each segment row gives an example index, an offset in seconds from the
    overlap start, and the number of complete windows in that segment.
    """

    def __init__(
        self, examples: list[AVExample], segments: np.ndarray, config: DatasetConfig, encoder: EncoderConfig
    ) -> None:
        super().__init__(examples, config, encoder)
        self.frames, self.segments = config.segment_frames, segments

    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        generator = self.generator(index)
        for attempt in range(self.config.attempts):
            example_index, start, windows = self.segments[(index + attempt * 7919) % len(self.segments)]
            frames = self.encoder.total_frames + self.config.window_stride * (int(windows) - 1)
            sample = self.sample(self.examples[int(example_index)], generator, float(start), frames, anchored=True)
            if sample is not None:
                # Pad short tail segments for batching. The window count excludes the padding.
                missing = self.frames - sample["frames"].shape[0]
                return sample | {
                    "frames": torch.cat((sample["frames"], sample["frames"][-1:].expand(missing, -1, -1, -1))),
                    "waveform": torch.nn.functional.pad(
                        sample["waveform"], (0, missing * self.encoder.sample_rate // self.encoder.video_rate)
                    ),
                    "windows": torch.tensor(int(windows)),
                }
        raise RuntimeError(f"No readable segment near {index} after {self.config.attempts} tries")


def build_training_dataset(config: DatasetConfig, encoder: EncoderConfig) -> TrainingSegmentDataset:
    """Index full segments and usable tails from the training duration tables.

    Apply whole repeats by copying segment rows. Sample a fractional repeat
    at its configured probability for each row.
    """
    generator = np.random.default_rng(config.seed)
    examples: list[AVExample] = []
    parts = []
    for name, source in config.sources.items():
        if source.weight <= 0:
            continue
        table = pandas.read_parquet(f"{config.durations}/{name}_train.parquet")
        length, window, stride, rate = (
            config.segment_frames,
            encoder.total_frames,
            config.window_stride,
            encoder.video_rate,
        )
        full_windows = (length - window) // stride + 1
        # Reserve the extra frame interval that clip decoding requires.
        usable = (table.duration.to_numpy() - 1 / rate).clip(min=0)
        counts = np.floor(usable * rate / length).astype(np.int64)
        tails = (np.floor((usable * rate - counts * length - window) / stride) + 1).clip(0, full_windows - 1)
        owners = np.repeat(np.arange(len(table)), counts)
        starts = length / rate * (np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts))
        tailed = np.flatnonzero(tails > 0)
        segments = np.concatenate(
            (
                np.stack((owners, starts, np.full(len(owners), full_windows)), axis=1),
                np.stack((tailed, counts[tailed] * length / rate, tails[tailed]), axis=1),
            )
        )
        segments[:, 0] += len(examples)
        whole, fraction = divmod(source.repeats, 1.0)
        parts.extend([segments] * int(whole) + [segments[generator.random(len(segments)) < fraction]])
        examples.extend(key_examples(name, source, table.key.tolist()))
        print(f"{name}: {len(table)} recordings, {len(segments)} segments, repeats {source.repeats}", flush=True)
    return TrainingSegmentDataset(examples, np.concatenate(parts), config, encoder)


def build_evaluation_datasets(config: DatasetConfig, split: str, encoder: EncoderConfig) -> dict[str, ClipDataset]:
    """Build one unmirrored clip dataset per available split file."""
    config = config.model_copy(update={"clips": config.validation_clips, "mirror_probability": 0.0})
    datasets = {}
    for name, source in config.sources.items():
        filesystem, path = fsspec.core.url_to_fs(source.splits.format(split=split))
        if filesystem.exists(path):
            keys = filesystem.cat_file(path).decode().split()
            datasets[name] = ClipDataset(key_examples(name, source, keys), config, encoder)
    return datasets
