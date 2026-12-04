import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
import fsspec
import numpy as np
import pandas
import pyarrow.parquet
import torch
from fsspec.utils import read_block
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchcodec.transforms import Resize
from configs.loading import load_run_settings
from configs.schema import DatasetConfig, EncoderConfig, PretrainConfig, SourceConfig


@dataclass(frozen=True)
class AVExample:

    media_path: str
    dataset: str
    audio_path: str | None = None
    ambisonic_path: str | None = None
    media_span: tuple[int, int] | None = None


def read_shard_span(path: str, offset: int, length: int) -> bytes:
    with fsspec.open(path, "rb") as stream:
        return read_block(stream, offset, length)


def key_examples(name: str, source: SourceConfig, keys: list[str]) -> list[AVExample]:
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

    def __init__(self, examples: list[AVExample], config: DatasetConfig, encoder: EncoderConfig) -> None:
        self.config, self.encoder, self.examples = config, encoder, examples
        self.frames = encoder.total_frames

    def __len__(self) -> int:
        return self.config.clips

    def open(self, example: AVExample) -> tuple[VideoDecoder, AudioDecoder, float, float]:
        media = example.media_path
        if example.media_span is not None:
            media = read_shard_span(media, *example.media_span)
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
            pixels = pixels.flip(-1)
            channel_order = [1, 0] + list(range(2, len(waveform)))
            waveform = waveform[channel_order]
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


def plan_segments(durations: NDArray[np.float64], config: DatasetConfig, encoder: EncoderConfig) -> NDArray[np.float64]:
    segment_frames = config.segment_frames
    window_frames, stride, rate = encoder.total_frames, config.window_stride, encoder.video_rate
    windows_per_segment = (segment_frames - window_frames) // stride + 1
    # Reserve one frame interval for decoding the last audio step.
    usable_seconds = (durations - 1 / rate).clip(min=0)
    full_counts = np.floor(usable_seconds * rate / segment_frames).astype(np.int64)
    remaining_frames = usable_seconds * rate - full_counts * segment_frames
    tail_windows = (np.floor((remaining_frames - window_frames) / stride) + 1).clip(0, windows_per_segment - 1)
    recording_indices = np.repeat(np.arange(len(durations)), full_counts)
    first_segment_indices = np.cumsum(full_counts) - full_counts
    local_indices = np.arange(full_counts.sum()) - np.repeat(first_segment_indices, full_counts)
    full_starts = segment_frames / rate * local_indices
    # Each row stores the recording index, start time in seconds, and valid window count.
    full_segments = np.column_stack(
        (recording_indices, full_starts, np.full(len(recording_indices), windows_per_segment))
    )
    tail_indices = np.flatnonzero(tail_windows > 0)
    tail_starts = full_counts[tail_indices] * segment_frames / rate
    tail_segments = np.column_stack((tail_indices, tail_starts, tail_windows[tail_indices]))
    return np.concatenate((full_segments, tail_segments))


def build_training_dataset(config: DatasetConfig, encoder: EncoderConfig) -> TrainingSegmentDataset:
    generator = np.random.default_rng(config.seed)
    examples: list[AVExample] = []
    parts = []
    for name, source in config.sources.items():
        if source.weight <= 0:
            continue
        table = pandas.read_parquet(f"{config.durations}/{name}_train.parquet")
        segments = plan_segments(table.duration.to_numpy(), config, encoder)
        segments[:, 0] += len(examples)
        whole_repeats, fractional_repeat = divmod(source.repeats, 1.0)
        parts.extend([segments] * int(whole_repeats))
        parts.append(segments[generator.random(len(segments)) < fractional_repeat])
        examples.extend(key_examples(name, source, table.key.tolist()))
        print(f"{name}: {len(table)} recordings, {len(segments)} segments, repeats {source.repeats}", flush=True)
    return TrainingSegmentDataset(examples, np.concatenate(parts), config, encoder)


def read_source_splits(sources: dict[str, SourceConfig], split: str) -> Iterator[tuple[str, SourceConfig, list[str]]]:
    for name, source in sources.items():
        filesystem, path = fsspec.core.url_to_fs(source.splits.format(split=split))
        if filesystem.exists(path):
            yield name, source, filesystem.cat_file(path).decode().split()


def build_evaluation_datasets(config: DatasetConfig, split: str, encoder: EncoderConfig) -> dict[str, ClipDataset]:
    config = config.model_copy(update={"clips": config.validation_clips, "mirror_probability": 0.0})
    return {
        name: ClipDataset(key_examples(name, source, keys), config, encoder)
        for name, source, keys in read_source_splits(config.sources, split)
    }


def write_durations(config_path: Path, output: Path, split: str, workers: int) -> None:
    config = PretrainConfig.model_validate(load_run_settings(config_path, []))
    output.mkdir(parents=True, exist_ok=True)
    for name, source, keys in read_source_splits(config.data.sources, split):
        if source.samples is not None:
            with fsspec.open(source.samples, "rb") as handle:
                samples = pandas.read_parquet(handle, columns=["media_id", "duration_s"]).set_index("media_id")
            durations = samples.loc[keys, "duration_s"].astype(float).tolist()
        else:
            dataset = ClipDataset(key_examples(name, source, keys), config.data, config.encoder)
            loader = DataLoader(dataset.examples, batch_size=None, num_workers=workers, collate_fn=dataset.duration)
            durations = [float(value) for value in loader]
        table = pandas.DataFrame({"key": keys, "duration": durations})
        table.to_parquet(output / f"{name}_{split}.parquet", index=False)
        readable = table.duration > 0
        hours = table.duration[readable].sum() / 3600
        print(f"{name} {split}: {len(table)} recordings, {int(readable.sum())} readable, {hours:.1f} hours", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--workers", type=int, default=28)
    args = parser.parse_args()
    write_durations(args.config, args.output, args.split, args.workers)
