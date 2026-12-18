import argparse
import io
import json
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from einops import rearrange
from numpy.typing import NDArray
from pyarrow import parquet
from torch import Tensor
from torch.nn.functional import pad
from torch.utils.data import Dataset
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchcodec.transforms import Resize
from SpeakUp.configs.loading import load_run_settings
from SpeakUp.configs.schema import DatasetConfig, EncoderConfig, PretrainConfig
from SpeakUp.stage1.clips import AVExample, ClipDataset, key_examples, read_shard_span
from SpeakUp.stage2.configs.schema import StageTwoConfig, SyntheticAcousticsConfig
from SpeakUp.stage2.data.latents import game_controls, stage2_controls
from SpeakUp.stage2.data.panoramic_turn import TurnWindow, perspective, rotate_foa
from SpeakUp.stage2.data.starss import StarssRecording, choose_recordings, starss_windows
from SpeakUp.stage2.data.synthetic import render_stereo, render_view


def open_panorama(video: str | Path, waveform: str | Path, rate: int) -> tuple[VideoDecoder, AudioDecoder]:
    camera = VideoDecoder(video, seek_mode="exact", transforms=[Resize((360, 720))])
    audio = AudioDecoder(waveform, sample_rate=rate)
    return camera, audio


def panorama_clip(
    row: TurnWindow,
    camera: VideoDecoder,
    audio: AudioDecoder,
    config: EncoderConfig,
    direction: float,
    settings: StageTwoConfig,
    group: int,
) -> dict[str, Tensor]:
    context, future = config.context_frames, settings.data.forecast_steps
    count = context + future
    rate = config.video_rate
    step_samples = config.sample_rate // rate
    start = row.cutoff - context / rate
    timestamps = [start + (step + 1) / rate for step in range(count)]
    media = camera.get_frames_played_at(seconds=timestamps).data
    waveform = audio.get_samples_played_in_range(start_seconds=start, stop_seconds=timestamps[-1]).data
    samples = count * step_samples
    if waveform.shape[0] != 4 or abs(waveform.shape[-1] - samples) > 1:
        raise ValueError("The panorama needs one aligned four-channel audio window.")
    padded = pad(waveform, (0, samples - waveform.shape[-1]))
    commands = torch.tensor([-direction, 0.0, direction], dtype=torch.float32)
    fractions = (torch.arange(1, future + 1, dtype=torch.float32) / settings.data.turn_steps).clamp(max=1)
    future_headings = row.heading + commands[:, None] * fractions
    opening = perspective(
        media[:context],
        torch.full((context,), row.heading, dtype=torch.float32),
        config.image_size,
        settings.data.field_of_view_degrees,
    )
    future_views = perspective(
        media[context:].repeat(len(commands), 1, 1, 1),
        future_headings.flatten(),
        config.image_size,
        settings.data.field_of_view_degrees,
    )
    trajectories = torch.cat((commands.new_full((len(commands), context), row.heading), future_headings), dim=1)
    source = rearrange(padded, "channel (time sample) -> time channel sample", time=count)
    waveforms = rotate_foa(source.repeat(len(commands), 1, 1), trajectories.flatten())
    waveforms[:, 2:] = 0
    stereo = rearrange(waveforms, "(branch time) channel sample -> branch channel (time sample)", branch=len(commands))
    frames = torch.cat(
        (
            opening[None].expand(len(commands), -1, -1, -1, -1),
            future_views.unflatten(0, (len(commands), future)),
        ),
        dim=1,
    )
    increments = torch.diff(trajectories, dim=1, prepend=trajectories[:, :1])
    bearing = float("nan") if row.source is None else float(row.source - row.heading)
    return {
        "frames": frames,
        "waveform": stereo,
        "actions": increments[..., None],
        "bearing": torch.full((len(commands),), bearing, dtype=torch.float32),
        "group": torch.full((len(commands),), group, dtype=torch.int64),
    }


def source_examples(
    name: str, dataset: DatasetConfig, encoder: EncoderConfig, catalogs: dict[str, Path]
) -> list[AVExample]:
    if name in catalogs:
        with catalogs[name].open() as lines:
            entries = (json.loads(line)["source"] for line in lines)
            return [AVExample(row["path"], name) for row in entries if row["split"] == "train"]
    source = dataset.sources[name]
    table = pd.read_parquet(Path(dataset.durations) / f"{name}_train.parquet")
    seconds = (encoder.total_frames + 1) / encoder.video_rate
    return key_examples(name, source, table.loc[table.duration >= seconds, "key"].unique().tolist())


class MediaSource(Dataset[dict[str, Tensor]]):

    def __init__(
        self, name: str, count: int, original: PretrainConfig, settings: StageTwoConfig, encoder: EncoderConfig
    ) -> None:
        self.name, self.count = name, count
        examples = source_examples(name, original.data, encoder, settings.data.source_catalogs)
        examples = [
            example
            for example in examples
            if not any(token in example.media_path for token in settings.data.held_out_media_tokens)
        ]
        if not examples:
            raise ValueError(f"No training recordings available for {name}.")
        self.examples = examples
        config = original.data.model_copy(update={"clips": count, "mirror_probability": 0.0, "seed": settings.fit.seed})
        self.dataset = ClipDataset(examples, config, encoder)
        self.attempts = original.data.attempts

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        for attempt in range(self.attempts):
            position = index + attempt * 7919
            example = self.examples[position % len(self.examples)]
            clip = self.dataset.sample(example, self.dataset.generator(position))
            if clip is None:
                continue
            frames = clip["frames"]
            waveform = clip["waveform"]
            return {"frames": frames, "waveform": waveform, "actions": waveform.new_zeros((frames.shape[0], 1))}
        raise RuntimeError(f"No readable {self.name} clip after {self.attempts} examples")


class GameSource(Dataset[dict[str, Tensor]]):

    def __init__(
        self,
        split: str,
        count: int,
        original: PretrainConfig,
        settings: StageTwoConfig,
        encoder: EncoderConfig,
    ) -> None:
        self.split, self.settings, self.encoder = split, settings, encoder
        source = original.data.sources["opencs2"]
        excluded = {settings.data.held_out_game_match}
        if split == "train":
            for evaluation in ("validation", "test"):
                evaluation_keys = Path(source.splits.format(split=evaluation)).read_text().split()
                excluded.update(key.split("-", 1)[0] for key in evaluation_keys)
        keys = Path(source.splits.format(split=split)).read_text().split()
        allowed = [key for key in keys if key.split("-", 1)[0] not in excluded]
        table = pd.read_parquet(
            source.samples,
            columns=["media_id", "duration_s", "shard_path", "mp4_offset", "mp4_size", "ticks_offset", "ticks_size"],
        )
        seconds = (encoder.total_frames + 1) / encoder.video_rate
        table = table[table.media_id.isin(allowed) & (table.duration_s > seconds) & (table.ticks_size > 0)]
        table = table.drop_duplicates("media_id").sample(frac=1, random_state=settings.fit.seed)
        if table.empty:
            raise ValueError(f"No usable OpenCS2 recordings for {split}.")
        self.table = table.reset_index(drop=True)
        self.count = min(count, len(self.table))
        self.source = source
        self.dataset = ClipDataset(
            [],
            original.data.model_copy(update={"clips": 1, "mirror_probability": 0.0, "seed": settings.fit.seed}),
            encoder,
        )
        self.attempts = original.data.attempts

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        seconds = (self.encoder.total_frames + 1) / self.encoder.video_rate
        for attempt in range(self.attempts):
            position = index + attempt * 7919
            row = self.table.iloc[position % len(self.table)]
            media = f"{self.source.root}/{row['shard_path']}"
            raw = read_shard_span(media, row["ticks_offset"], row["ticks_size"])
            ticks = parquet.read_table(io.BytesIO(raw), columns=["t", "active", "delta_pitch", "delta_yaw", "is_alive"])
            stop = min(float(row["duration_s"]) - seconds, float(ticks["t"][-1].as_py()) - seconds)
            if stop <= 0:
                continue
            random = np.random.default_rng([self.settings.fit.seed, position])
            start = float(random.uniform(0, stop))
            controls = game_controls(
                ticks,
                start,
                self.encoder.total_frames,
                self.encoder.video_rate,
                self.settings.data.minimum_game_ticks,
            )
            if controls is None:
                continue
            example = AVExample(media, "opencs2", media_span=(row["mp4_offset"], row["mp4_size"]))
            clip = self.dataset.sample(example, torch.Generator(), start=start)
            if clip is None:
                continue
            return {"frames": clip["frames"], "waveform": clip["waveform"], "actions": controls}
        raise RuntimeError(f"No readable OpenCS2 clip for {self.split} after {self.attempts} examples")


class Sphere360Source(Dataset[dict[str, Tensor]]):

    def __init__(self, count: int, original: PretrainConfig, settings: StageTwoConfig, encoder: EncoderConfig) -> None:
        examples = source_examples("sphere360", original.data, encoder, settings.data.source_catalogs)
        examples = [
            example
            for example in examples
            if example.ambisonic_path is not None
            and not any(token in example.media_path for token in settings.data.held_out_media_tokens)
        ]
        if not examples:
            raise ValueError("No training recordings available for sphere360.")
        self.examples, self.count, self.settings, self.encoder = examples, count, settings, encoder
        self.attempts = original.data.attempts

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        config = self.encoder
        horizon = self.settings.data.forecast_steps / config.video_rate
        for attempt in range(self.attempts):
            position = index + attempt * 7919
            example = self.examples[position % len(self.examples)]
            random = np.random.default_rng([self.settings.fit.seed, position])
            try:
                camera, audio = open_panorama(example.media_path, example.ambisonic_path, config.sample_rate)
                begin = max(
                    float(camera.metadata.begin_stream_seconds or 0), float(audio.metadata.begin_stream_seconds or 0)
                )
                end = min(camera.metadata.end_stream_seconds, float(audio.metadata.duration_seconds))
                if begin + (config.total_frames + 1) / config.video_rate >= end:
                    continue
                cutoff = float(random.uniform(begin + config.context_frames / config.video_rate, end - horizon))
                row = TurnWindow(
                    "sphere360",
                    "train",
                    example.media_path,
                    example.media_path,
                    cutoff,
                    float(random.uniform(-180, 180)),
                    None,
                    None,
                )
                direction = float(random.uniform(*self.settings.data.training_turn_degrees))
                return panorama_clip(row, camera, audio, config, direction, self.settings, position)
            except (RuntimeError, ValueError, IndexError, OSError):
                continue
        raise RuntimeError(f"No readable sphere360 clip after {self.attempts} examples")


class PanoramaSource(Dataset[dict[str, Tensor]]):

    def __init__(self, split: str, original: PretrainConfig, settings: StageTwoConfig) -> None:
        data = settings.data
        if data.panorama_media is None:
            raise ValueError("Configure data.panorama_media with the STARSS23 root.")
        self.settings = settings
        self.config = data.encoder_for_forecast(original.encoder)
        recordings = choose_recordings(data.panorama_media, split, data.panorama_recordings[split], settings.fit.seed)
        rooms = {name: index for index, name in enumerate(sorted({entry.group for entry in recordings}))}
        random = np.random.default_rng(settings.fit.seed)
        rate = self.config.video_rate
        self.cases: list[tuple[StarssRecording, TurnWindow, float, int]] = []
        for recording in recordings:
            camera, audio = open_panorama(recording.video, recording.audio, self.config.sample_rate)
            audio_start = float(audio.metadata.begin_stream_seconds or 0)
            begin = max(float(camera.metadata.begin_stream_seconds or 0), audio_start)
            end = min(camera.metadata.end_stream_seconds, audio_start + float(audio.metadata.duration_seconds))
            windows = starss_windows(
                recording,
                begin + self.config.context_frames / rate,
                end - data.forecast_steps / rate,
                data.turn_steps / rate,
                data.minimum_spacing_seconds,
                data.cases_per_recording[split],
                random,
            )
            for row in windows:
                direction = (
                    float(random.uniform(*data.training_turn_degrees))
                    if split == "train"
                    else data.evaluation_turn_degrees
                )
                self.cases.append((recording, row, direction, rooms[row.group]))
        if not self.cases:
            raise ValueError(f"No stable STARSS23 cues with sufficient context and forecast time for {split}.")
        self.decoders: OrderedDict[StarssRecording, tuple[VideoDecoder, AudioDecoder]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.cases)

    def open_recording(self, recording: StarssRecording) -> tuple[VideoDecoder, AudioDecoder]:
        if recording in self.decoders:
            self.decoders.move_to_end(recording)
        else:
            self.decoders[recording] = open_panorama(recording.video, recording.audio, self.config.sample_rate)
            if len(self.decoders) > 8:
                self.decoders.popitem(last=False)
        return self.decoders[recording]

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        recording, row, direction, group = self.cases[index]
        camera, audio = self.open_recording(recording)
        return panorama_clip(row, camera, audio, self.config, direction, self.settings, group)


def load_sounds(path: Path, sample_rate: int) -> tuple[NDArray[np.float32], ...]:
    sounds = []
    for file in sorted(path.glob("*.wav")):
        signal = AudioDecoder(file, sample_rate=sample_rate, num_channels=1).get_all_samples().data[0]
        if signal.numel() and float(signal.square().mean()) > 1e-8:
            sounds.append(signal.numpy())
    if not sounds:
        raise ValueError(f"No usable audio in {path}.")
    return tuple(sounds)


def synthetic_scene(
    scene_index: int,
    sounds: tuple[NDArray[np.float32], ...],
    config: EncoderConfig,
    settings: StageTwoConfig,
    acoustics: SyntheticAcousticsConfig,
) -> dict[str, Tensor]:
    random = np.random.default_rng([settings.fit.seed, scene_index])
    layout = int(random.integers(2**31))
    bearing = float(random.uniform(52, 60)) * (-1 if scene_index % 2 else 1)
    direction = float(random.uniform(*settings.data.training_turn_degrees))
    future = settings.data.forecast_steps
    motion = np.minimum(np.arange(1, future + 1) / settings.data.turn_steps, 1.0)
    headings = np.concatenate(
        (np.zeros((3, config.context_frames)), np.array([-direction, 0, direction])[:, None] * motion), axis=1
    )
    angles, inverse = np.unique(headings, return_inverse=True)
    pixels = np.stack(
        [
            render_view(layout, angle, config.image_size, settings.data.field_of_view_degrees, bearing)
            for angle in angles
        ]
    )
    frames = rearrange(torch.from_numpy(pixels), "view h w c -> view c h w")
    samples_per_frame = config.sample_rate // config.video_rate
    cue = sounds[int(random.integers(len(sounds)))]
    cue = np.roll(cue, int(random.integers(len(cue))))
    stereo = torch.stack(
        [render_stereo(cue, pose, bearing, config.sample_rate, samples_per_frame, acoustics) for pose in headings]
    )
    # Interpolation across the first turn must not change the observed audio.
    cutoff = config.context_frames * samples_per_frame
    stereo[..., :cutoff] = stereo[1:2, ..., :cutoff].clone()
    ticks = np.arange(headings.shape[1] * samples_per_frame)
    other = sounds[int(random.integers(len(sounds)))]
    background = torch.from_numpy(other[(ticks + int(random.integers(len(other)))) % len(other)])
    strength = float(random.uniform(0.05, 0.6))
    stereo = stereo + strength * background
    stereo *= 0.75 / stereo[..., :cutoff].abs().amax().clamp_min(1e-6)
    stereo.clamp_(-1, 1)
    waveform = torch.cat((stereo, torch.zeros_like(stereo)), dim=1)
    indices = torch.as_tensor(inverse.reshape(headings.shape))
    commands = np.diff(headings, axis=1, prepend=headings[:, :1])
    return {
        "frames": frames[indices].float(),
        "waveform": waveform,
        "bearing": torch.full((3,), bearing),
        "group": torch.full((3,), scene_index),
        "actions": torch.tensor(commands[..., None], dtype=torch.float32),
    }


class SyntheticSource(Dataset[dict[str, Tensor]]):
    def __init__(self, settings: StageTwoConfig, encoder: EncoderConfig) -> None:
        data = settings.data
        if data.synthetic_scenes is None or data.synthetic_acoustics is None or data.synthetic_sounds is None:
            raise ValueError("Configure the synthetic scene count, acoustics and sounds.")
        self.count = data.synthetic_scenes
        self.settings, self.encoder = settings, encoder
        self.acoustics = SyntheticAcousticsConfig.model_validate(
            load_run_settings(Path(__file__).resolve().parents[1] / "configs" / data.synthetic_acoustics, [])
        )
        self.sounds = load_sounds(data.synthetic_sounds, encoder.sample_rate)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return synthetic_scene(index, self.sounds, self.encoder, self.settings, self.acoustics)


def raw_source(name: str, settings: StageTwoConfig, original: PretrainConfig) -> Dataset[dict[str, Tensor]]:
    encoder = settings.data.encoder_for_forecast(original.encoder)
    if name.startswith("panorama-"):
        return PanoramaSource(name.removeprefix("panorama-"), original, settings)
    if name == "synthetic":
        return SyntheticSource(settings, encoder)
    count = settings.data.source_clips[name]
    if name == "sphere360":
        return Sphere360Source(count, original, settings, encoder)
    if name in ("opencs2", "opencs2-test", "opencs2-validation"):
        return GameSource(name.partition("-")[2] or "train", count, original, settings, encoder)
    if name not in settings.fit.observational_sources:
        raise ValueError(f"Unrecognized controlled source {name}")
    return MediaSource(name, count, original, settings, encoder)


class StageTwoSource(Dataset[dict[str, Tensor]]):
    """Each item has a branch axis, including single recorded clips."""

    def __init__(self, name: str, settings: StageTwoConfig, *, labels: bool = False) -> None:
        original = PretrainConfig.from_checkpoint(settings.fit.checkpoint)
        self.samples = raw_source(name, settings, original)
        self.known = name not in settings.fit.observational_sources
        self.labels = labels
        self.controls = settings.fit.recorded_controls
        if not self.known and not self.controls.validity_flag:
            raise ValueError("Observational sources require control validity flags.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        clip = self.samples[index]
        frames, waveform, actions = clip["frames"], clip["waveform"], clip["actions"]
        if frames.ndim == 4:
            frames, waveform, actions = frames[None], waveform[None], actions[None]
        width = self.controls.buttons + len(self.controls.axis_scales)
        packed = stage2_controls(actions, width, self.known)
        batch = {
            "frames": frames,
            "waveform": waveform,
            "actions": packed if self.controls.validity_flag else packed[..., 1:],
        }
        if self.labels:
            batch.update(bearing=clip["bearing"][0], group=clip["group"][0])
        return batch


def command_line() -> None:
    parser = argparse.ArgumentParser(description="Inspect a raw Stage 2 episode before encoding.")
    parser.add_argument("config", type=Path)
    parser.add_argument("--index", type=int, default=0)
    commands = parser.add_subparsers(dest="kind", required=True)
    panorama = commands.add_parser("panorama")
    panorama.add_argument("split", choices=("train", "validation", "test"))
    media = commands.add_parser("media")
    media.add_argument("source")
    commands.add_parser("synthetic")
    args = parser.parse_args()
    settings = StageTwoConfig.model_validate(load_run_settings(args.config, []))
    match args.kind:
        case "panorama":
            name = f"panorama-{args.split}"
        case "media":
            name = args.source
        case "synthetic":
            name = "synthetic"
    dataset = StageTwoSource(name, settings)
    print(name, len(dataset), {key: tuple(value.shape) for key, value in dataset[args.index].items()})


if __name__ == "__main__":
    command_line()
