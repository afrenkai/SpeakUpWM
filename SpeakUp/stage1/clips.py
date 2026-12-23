import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
import fsspec
import numpy as np
import pandas
import torch
from fsspec.utils import read_block
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchcodec.transforms import Resize
from SpeakUp.configs.loading import load_run_settings
from SpeakUp.configs.stage_1.stage_1_schema import DatasetConfig, PretrainConfig, SourceConfig
from SpeakUp.models.schema import EncoderConfig


@dataclass(frozen=True)
class AVExample:
    """Locate a recording in a file or a byte range of a shard, with optional separate audio."""

    media_path: str
    dataset: str
    audio_path: str | None = None
    ambisonic_path: str | None = None
    media_span: tuple[int, int] | None = None


def read_shard_span(path: str, offset: int, length: int) -> bytes:
    """
    Read a slice of the shard by byte offset.

    @param: path - Shard path or filesystem URL. (str)
    @param: offset - Starting byte offset. (int)
    @param: length - Number of bytes to read. (int)

    Returns:
        bytes - Media bytes from the specified range.
    """
    with fsspec.open(path, "rb") as stream:
        return read_block(stream, offset, length)


def key_examples(name: str, source: SourceConfig, keys: list[str]) -> list[AVExample]:
    """
    Resolve media IDs to paths or shard offsets.

    @param: name - Dataset source name. (str)
    @param: source - Path layout or shard catalog. (SourceConfig)
    @param: keys - Media IDs to resolve. (list[str])

    Returns:
        list[AVExample] - Recording descriptors for the requested keys.
    """
    if source.samples is not None:
        columns = ["media_id", "shard_path", "mp4_offset", "mp4_size"]
        table = pandas.read_parquet(source.samples, columns=columns).set_index("media_id")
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
    """Sample fixed-length clips from the time shared by the audio and video tracks.

    Each index seeds its own generator so random offsets and retries do not depend on which loader worker
    reads the clip.
    """

    def __init__(self, examples: list[AVExample], config: DatasetConfig, encoder: EncoderConfig) -> None:
        """
        Set the recordings and clip length.

        @param: examples - Available recordings. (list[AVExample])
        @param: config - Sampling and retry settings. (DatasetConfig)
        @param: encoder - Frame size, clip length and sampling rates. (EncoderConfig)

        Returns:
            None
        """
        self.config, self.encoder, self.examples = config, encoder, examples
        self.frames = encoder.total_frames

    def __len__(self) -> int:
        """
        Clips per epoch.

        Returns:
            int - Configured number of clip draws per epoch.
        """
        return self.config.clips

    def open(self, example: AVExample) -> tuple[VideoDecoder, AudioDecoder, float, float]:
        """
        Open both decoders and return the time interval covered by both tracks, in seconds.

        @param: example - Recording and any separate audio file. (AVExample)

        Returns:
            tuple[VideoDecoder, AudioDecoder, float, float] - Video decoder, audio decoder and shared
            start and end times in seconds.
        """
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
        """
        Read a fixed or random window. Return None if it doesn't fit or can't be decoded.

        With anchored=True the start is relative to the overlap between the audio and video streams.
        Otherwise it is a timestamp in seconds. A missing start picks a random offset.

        @param: example - Recording to decode. (AVExample)
        @param: generator - Random source for sampling and augmentation. (torch.Generator)
        @param: start - Requested start in seconds, or None to sample a window. (float | None)
        @param: frames - Number of frames to read. (int | None)
        @param: anchored - Measure the start from the first shared timestamp. (bool)

        Returns:
            dict[str, Tensor] | None - Frame and waveform tensors, or None for an unreadable or incomplete
            window.
        """
        frames, rate = frames or self.frames, self.encoder.video_rate
        duration, margin = frames / rate, 1 / rate
        samples = frames * self.encoder.samples_per_frame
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
            omni, left, up, front = waveform
            waveform = torch.stack((omni + left, omni - left, up, front))
        else:
            waveform = torch.nn.functional.pad(waveform, (0, 0, 0, 2))
        if float(torch.rand(1, generator=generator)) < self.config.mirror_probability:
            pixels = pixels.flip(-1)
            # Mirroring the image also reverses which ear is closer to a visible source.
            waveform = waveform[[1, 0, 2, 3]]
        return {"frames": pixels, "waveform": waveform}

    def duration(self, example: AVExample) -> float:
        """
        Shared duration in seconds, negative on failure.

        @param: example - Recording to inspect. (AVExample)

        Returns:
            float - Overlap in seconds, or -1 if the recording cannot be opened.
        """
        try:
            opened = self.open(example)
        except (RuntimeError, ValueError, IndexError):
            return -1.0
        return opened[3] - opened[2]

    def generator(self, index: int) -> torch.Generator:
        """
        Seed a local generator from the dataset seed and clip index.

        @param: index - Dataset position used to derive the seed. (int)

        Returns:
            torch.Generator - Generator reproducible for this index and dataset seed.
        """
        return torch.Generator().manual_seed(self.config.seed * 1_000_067 + index)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """
        Retry until a clip decodes or attempts run out.

        @param: index - Clip draw within the epoch. (int)

        Returns:
            dict[str, Tensor] - Decoded RGB frames and synchronized waveform.

        Raises:
            RuntimeError: If all configured decoding attempts failed.
        """
        generator = self.generator(index)
        for attempt in range(self.config.attempts):
            example = self.examples[int(torch.randint(len(self.examples), (1,), generator=generator))]
            sample = self.sample(example, generator)
            if sample is not None:
                return sample
        raise RuntimeError(f"No readable clip after {self.config.attempts} examples")


class TrainingSegmentDataset(ClipDataset):
    """Decode several overlapping windows in one pass through a recording.

    Short final segments are padded for batching. The window count tells the trainer how much of the
    segment contains usable targets.
    """

    def __init__(
        self, examples: list[AVExample], segments: np.ndarray, config: DatasetConfig, encoder: EncoderConfig
    ) -> None:
        """
        Set the segment plan and padding length.

        @param: examples - Recordings addressed by the plan. (list[AVExample])
        @param: segments - Rows of recording index, start and window count. (np.ndarray)
        @param: config - Segment length, stride and retry settings. (DatasetConfig)
        @param: encoder - Window size and sampling rates. (EncoderConfig)

        Returns:
            None
        """
        super().__init__(examples, config, encoder)
        self.frames, self.segments = config.segment_frames, segments

    def __len__(self) -> int:
        """
        Include partial segments with usable windows.

        Returns:
            int - Number of planned segments, including usable tails.
        """
        return len(self.segments)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """
        Decode a planned segment and return its count of complete windows.

        Repeat the final image and append silence to reach the batch length. If the recording cannot be
        decoded, try other entries in the plan up to the configured attempt limit.

        @param: index - Starting row in the segment plan. (int)

        Returns:
            dict[str, Tensor] - Padded frames, waveform and number of valid windows.

        Raises:
            RuntimeError: If no candidate segment could be decoded within the retry limit.
        """
        generator = self.generator(index)
        for attempt in range(self.config.attempts):
            example_index, start, windows = self.segments[(index + attempt * 7919) % len(self.segments)]
            frames = self.encoder.total_frames + self.config.window_stride * (int(windows) - 1)
            sample = self.sample(self.examples[int(example_index)], generator, float(start), frames, anchored=True)
            if sample is not None:
                missing = self.frames - sample["frames"].shape[0]
                return sample | {
                    "frames": torch.cat((sample["frames"], sample["frames"][-1:].expand(missing, -1, -1, -1))),
                    "waveform": torch.nn.functional.pad(
                        sample["waveform"], (0, missing * self.encoder.samples_per_frame)
                    ),
                    "windows": torch.tensor(int(windows)),
                }
        raise RuntimeError(f"No readable segment near {index} after {self.config.attempts} tries")


def plan_segments(durations: NDArray[np.float64], config: DatasetConfig, encoder: EncoderConfig) -> NDArray[np.float64]:
    """
    List recording IDs, start times in seconds and window counts.

    A tail is usable if it contains at least one complete window. The window count lets the trainer
    discard any extra windows created by padding.

    @param: durations - Recording lengths in seconds. (NDArray[np.float64])
    @param: config - Segment length and window stride. (DatasetConfig)
    @param: encoder - Frame rate and full window length. (EncoderConfig)

    Returns:
        NDArray[np.float64] - Rows of recording index, relative start in seconds and valid window count.
    """
    segment_frames = config.segment_frames
    window_frames, stride, rate = encoder.total_frames, config.window_stride, encoder.video_rate
    windows_per_segment = config.windows_per_segment(encoder)
    usable_frames = (durations - 1 / rate).clip(min=0) * rate
    full_counts, remaining_frames = np.divmod(usable_frames, segment_frames)
    full_counts = full_counts.astype(np.int64)
    tail_windows = (np.floor((remaining_frames - window_frames) / stride) + 1).clip(0, windows_per_segment - 1)
    recording_indices = np.repeat(np.arange(len(durations)), full_counts)
    starts = np.cumsum(full_counts) - full_counts
    local_indices = np.arange(len(recording_indices)) - starts[recording_indices]
    full_starts = segment_frames / rate * local_indices
    full_segments = np.column_stack(
        (recording_indices, full_starts, np.full(len(recording_indices), windows_per_segment))
    )
    tail_indices = np.flatnonzero(tail_windows > 0)
    tail_starts = full_counts[tail_indices] * segment_frames / rate
    tail_segments = np.column_stack((tail_indices, tail_starts, tail_windows[tail_indices]))
    return np.concatenate((full_segments, tail_segments))


def build_training_dataset(config: DatasetConfig, encoder: EncoderConfig) -> TrainingSegmentDataset:
    """
    Build the segment plan and repeat each source according to its sampling weight.

    @param: config - Source definitions and segment sampling settings. (DatasetConfig)
    @param: encoder - Clip length and sampling rates. (EncoderConfig)

    Returns:
        TrainingSegmentDataset - Dataset backed by the combined segment plan.
    """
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
    """
    Yield keys for each available split file.

    @param: sources - Named recording sources. (dict[str, SourceConfig])
    @param: split - Partition whose key files to read. (str)

    Yields:
        tuple[str, SourceConfig, list[str]] - Source name, source configuration and list of media keys.
    """
    for name, source in sources.items():
        filesystem, path = fsspec.core.url_to_fs(source.splits.format(split=split))
        if filesystem.exists(path):
            yield name, source, filesystem.cat_file(path).decode().split()


def build_evaluation_datasets(config: DatasetConfig, split: str, encoder: EncoderConfig) -> dict[str, ClipDataset]:
    """
    Build one dataset per source with mirroring off.

    @param: config - Source definitions and sampling settings. (DatasetConfig)
    @param: split - Partition to evaluate. (str)
    @param: encoder - Clip dimensions and sampling rates. (EncoderConfig)

    Returns:
        dict[str, ClipDataset] - Unmirrored clip datasets keyed by source name.
    """
    config = config.model_copy(update={"clips": config.validation_clips, "mirror_probability": 0.0})
    return {
        name: ClipDataset(key_examples(name, source, keys), config, encoder)
        for name, source, keys in read_source_splits(config.sources, split)
    }


def write_durations(config_path: Path, output: Path, split: str, workers: int) -> None:
    """
    Write a Parquet table of clip durations per source.

    @param: config_path - Pretraining YAML file. (Path)
    @param: output - Directory for the per-source tables. (Path)
    @param: split - Partition to measure. (str)
    @param: workers - Parallel readers used to inspect recordings. (int)

    Returns:
        None - The duration tables are saved in the output directory.
    """
    config = PretrainConfig.model_validate(load_run_settings(config_path, []))
    output.mkdir(parents=True, exist_ok=True)
    for name, source, keys in read_source_splits(config.data.sources, split):
        if source.samples is not None:
            samples = pandas.read_parquet(source.samples, columns=["media_id", "duration_s"]).set_index("media_id")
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
