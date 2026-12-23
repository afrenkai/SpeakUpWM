"""Build training examples from recordings, panoramic camera turns and simulated rooms.

A branch is one possible continuation of an opening. Ordinary clips have one branch. A turn example has
three, ordered left, hold and right.
"""

import argparse
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from einops import rearrange
from numpy.typing import NDArray
from pyarrow import Table, parquet
from torch import Tensor
from torch.nn.functional import pad
from torch.utils.data import Dataset
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchcodec.transforms import Resize
from SpeakUp.configs.loading import load_run_settings
from SpeakUp.configs.stage_1.stage_1_schema import DatasetConfig, PretrainConfig
from SpeakUp.configs.stage_2.stage_2_schema import StageTwoConfig
from SpeakUp.models.schema import EncoderConfig
from SpeakUp.stage1.clips import AVExample, ClipDataset, key_examples, read_shard_span
from SpeakUp.stage2.data.starss import SourceWindow, StarssRecording, TurnWindow, choose_recordings, starss_windows
from SpeakUp.stage2.data.synthetic import render_stereo, render_view
from SpeakUp.stage2.models.spatial import perspective, rotate_foa


def open_panorama(video: str | Path, waveform: str | Path, rate: int) -> tuple[VideoDecoder, AudioDecoder]:
    """
    Open the panorama and resample its audio.

    @param: video - Panoramic video path. (str | Path)
    @param: waveform - Matching spatial audio path. (str | Path)
    @param: rate - Audio sampling rate in Hz. (int)

    Returns:
        tuple[VideoDecoder, AudioDecoder] - Video and audio decoders for the recording.
    """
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
    opening_only: bool = False,
) -> dict[str, Tensor]:
    """
    Render the opening or all three turns. Actions are degrees per frame.

    The three branches share the same opening. A 48-degree turn over four frames gives four 12-degree
    actions, followed by zeros. Both the image crop and the sound field follow the accumulated heading.

    @param: row - Cutoff and initial heading. (TurnWindow)
    @param: camera - Panoramic video decoder. (VideoDecoder)
    @param: audio - Aligned four-channel audio decoder. (AudioDecoder)
    @param: config - Frame rate, resolution and observation length. (EncoderConfig)
    @param: direction - Magnitude of the turn in degrees. (float)
    @param: settings - Forecast length and camera geometry. (StageTwoConfig)
    @param: opening_only - Stop at the observation cutoff. (bool)

    Returns:
        dict[str, Tensor] - Frames and waveform, with per-branch actions for full clips.

    Raises:
        ValueError: If the audio cannot be aligned to the requested video frames.
    """
    context, future = config.context_frames, 0 if opening_only else settings.data.forecast_steps
    count = context + future
    rate = config.video_rate
    start = row.cutoff - context / rate
    timestamps = [start + (step + 1) / rate for step in range(count)]
    media = camera.get_frames_played_at(seconds=timestamps).data
    waveform = audio.get_samples_played_in_range(start_seconds=start, stop_seconds=timestamps[-1]).data
    samples = count * config.samples_per_frame
    if waveform.shape[0] != 4 or abs(waveform.shape[-1] - samples) > 1:
        raise ValueError("The panorama needs one aligned four-channel audio window.")
    padded = pad(waveform, (0, samples - waveform.shape[-1]))
    headings = torch.full((context,), row.heading, dtype=torch.float32)
    opening = perspective(
        media[:context],
        headings,
        config.image_size,
        settings.data.field_of_view_degrees,
    )
    source = rearrange(padded, "channel (time sample) -> time channel sample", time=count)
    if opening_only:
        stereo = rotate_foa(source, headings)
        stereo[:, 2:] = 0
        return {"frames": opening, "waveform": rearrange(stereo, "time channel sample -> channel (time sample)")}
    commands = torch.tensor([-direction, 0.0, direction], dtype=torch.float32)
    fractions = (torch.arange(1, future + 1, dtype=torch.float32) / settings.data.turn_steps).clamp(max=1)
    turns = pad(torch.outer(commands, fractions), (context, 0))
    trajectories = row.heading + turns
    future_views = perspective(
        media[context:].repeat(len(commands), 1, 1, 1),
        trajectories[:, context:].flatten(),
        config.image_size,
        settings.data.field_of_view_degrees,
    )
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
    increments = torch.diff(turns, dim=1, prepend=turns[:, :1])
    return {
        "frames": frames,
        "waveform": stereo,
        "actions": increments[..., None],
    }


def source_examples(
    name: str, dataset: DatasetConfig, encoder: EncoderConfig, catalogs: dict[str, Path], count: int, seed: int
) -> list[AVExample]:
    """
    Read a catalog or sample clips from the duration table.

    @param: name - Source identifier. (str)
    @param: dataset - Recording sources and sampling configuration. (DatasetConfig)
    @param: encoder - Required clip length and sampling rates. (EncoderConfig)
    @param: catalogs - Source-specific recording catalogs. (dict[str, Path])
    @param: count - Requested sample count. (int)
    @param: seed - Seed for recording selection. (int)

    Returns:
        list[AVExample] - Recording descriptors for the selected source.
    """
    if name in catalogs:
        with catalogs[name].open() as lines:
            entries = (json.loads(line)["source"] for line in lines)
            return [AVExample(row["path"], name) for row in entries if row["split"] == "train"]
    source = dataset.sources[name]
    table = pd.read_parquet(Path(dataset.durations) / f"{name}_train.parquet")
    seconds = (encoder.total_frames + 1) / encoder.video_rate
    keys = table.loc[table.duration >= seconds, "key"].drop_duplicates()
    selected = keys.sample(n=min(len(keys), count), random_state=seed)
    return key_examples(name, source, selected.tolist())


class MediaSource(ClipDataset):
    """Recorded clips without action labels. Zero-filled controls stand in for the missing inputs."""

    def __init__(
        self, name: str, count: int, original: PretrainConfig, settings: StageTwoConfig, encoder: EncoderConfig
    ) -> None:
        """
        Skip held-out media and turn off mirroring.

        @param: name - Media source identifier. (str)
        @param: count - Number of clips to sample. (int)
        @param: original - Pretraining source definitions. (PretrainConfig)
        @param: settings - Recording exclusions and sampling settings. (StageTwoConfig)
        @param: encoder - Clip shape and sampling rates. (EncoderConfig)

        Returns:
            None

        Raises:
            ValueError: If no training recording survives filtering.
        """
        self.name, self.settings = name, settings
        examples = source_examples(
            name, original.data, encoder, settings.data.source_catalogs, count, settings.fit.seed
        )
        examples = [
            example
            for example in examples
            if not any(token in example.media_path for token in settings.data.held_out_media_tokens)
        ]
        if not examples:
            raise ValueError(f"No training recordings available for {name}.")
        config = original.data.model_copy(update={"clips": count, "mirror_probability": 0.0, "seed": settings.fit.seed})
        super().__init__(examples, config, encoder)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """
        Fill missing actions with zeros.

        @param: index - Clip draw within this source. (int)

        Returns:
            dict[str, Tensor] - Decoded clip with placeholder actions.

        Raises:
            RuntimeError: If all candidate recordings failed to decode.
        """
        for attempt in range(self.config.attempts):
            position = index + attempt * 7919
            example = self.examples[position % len(self.examples)]
            clip = self.sample(example, self.generator(position))
            if clip is None:
                continue
            frames = clip["frames"]
            waveform = clip["waveform"]
            return {"frames": frames, "waveform": waveform, "actions": waveform.new_zeros((frames.shape[0], 1))}
        raise RuntimeError(f"No readable {self.name} clip after {self.config.attempts} examples")


def game_controls(ticks: Table, start: float, frames: int, rate: int, minimum_ticks: int) -> Tensor | None:
    """
    Sum camera deltas and average movement keys per frame.

    Return None if a frame has too few ticks or the player dies during the window. A movement key held
    for half the ticks contributes 0.5 on its axis.

    @param: ticks - Timestamped gameplay inputs. (Table)
    @param: start - Clip offset in seconds. (float)
    @param: frames - Number of video intervals. (int)
    @param: rate - Video frames per second. (int)
    @param: minimum_ticks - Minimum observations in every interval. (int)

    Returns:
        Tensor | None - Per-frame controls, or None for sparse ticks or a player death.
    """
    bins = np.floor((ticks["t"].to_numpy() - start) * rate).astype(np.int64)
    indices = np.flatnonzero((bins >= 0) & (bins < frames))
    selected = bins[indices]
    counts = np.bincount(selected, minlength=frames)
    if np.any(counts < minimum_ticks) or not ticks["is_alive"].to_numpy()[indices].all():
        return None
    held_keys = ticks["active"].take(indices).to_pylist()
    movement = [
        (int("forward" in keys) - int("back" in keys), int("move_right" in keys) - int("move_left" in keys))
        for keys in held_keys
    ]
    yaw = -((ticks["delta_yaw"].to_numpy()[indices] + 180) % 360 - 180)
    pitch = ticks["delta_pitch"].to_numpy()[indices]
    controls = np.zeros((frames, 4), dtype=np.float32)
    np.add.at(controls, selected, np.column_stack((yaw, pitch, movement)))
    # Angular increments add over a frame. Key states describe the fraction of ticks held.
    controls[:, 2:] /= counts[:, None]
    return torch.from_numpy(controls)


class GameSource(ClipDataset):
    """Sample gameplay together with the camera motion and key presses recorded during each frame."""

    def __init__(
        self,
        split: str,
        count: int | None,
        original: PretrainConfig,
        settings: StageTwoConfig,
        encoder: EncoderConfig,
    ) -> None:
        """
        Filter by match and shuffle unique recordings.

        @param: split - Partition used to select matches. (str)
        @param: count - Number of gameplay clips. (int | None)
        @param: original - Pretraining recording sources. (PretrainConfig)
        @param: settings - Held-out match and input sampling rules. (StageTwoConfig)
        @param: encoder - Clip shape and sampling rates. (EncoderConfig)

        Returns:
            None

        Raises:
            ValueError: If no usable recordings match the split.
        """
        self.split, self.settings = split, settings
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
        self.source = source
        config = original.data.model_copy(
            update={
                "clips": len(table) if count is None else min(count, len(table)),
                "mirror_probability": 0.0,
                "seed": settings.fit.seed,
            }
        )
        super().__init__([], config, encoder)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """
        Look for a decodable window with enough live player ticks to reconstruct the controls.

        @param: index - Gameplay draw within the split. (int)

        Returns:
            dict[str, Tensor] - Decoded clip with frame-aligned controls.

        Raises:
            RuntimeError: If no readable window with valid controls was found.
        """
        seconds = (self.encoder.total_frames + 1) / self.encoder.video_rate
        for attempt in range(self.config.attempts):
            position = index + attempt * 7919
            row = self.table.iloc[position % len(self.table)]
            media = f"{self.source.root}/{row['shard_path']}"
            try:
                raw = read_shard_span(media, row["ticks_offset"], row["ticks_size"])
                ticks = parquet.read_table(
                    io.BytesIO(raw), columns=["t", "active", "delta_pitch", "delta_yaw", "is_alive"]
                )
            except (OSError, ValueError):
                continue
            if not len(ticks):
                continue
            stop = min(float(row["duration_s"]) - seconds, float(ticks["t"][-1].as_py()) - seconds)
            if stop <= 0:
                continue
            random = np.random.default_rng([self.settings.fit.seed, position])
            for start in random.uniform(0, stop, size=self.config.attempts).tolist():
                controls = game_controls(
                    ticks,
                    start,
                    self.encoder.total_frames,
                    self.encoder.video_rate,
                    self.settings.data.minimum_game_ticks,
                )
                if controls is not None:
                    break
            else:
                continue
            example = AVExample(media, "opencs2", media_span=(row["mp4_offset"], row["mp4_size"]))
            try:
                clip = self.sample(example, torch.Generator(), start=start)
            except OSError:
                continue
            if clip is None:
                continue
            return {**clip, "actions": controls}
        raise RuntimeError(f"No readable OpenCS2 clip for {self.split} after {self.config.attempts} examples")


class TimelineSource(ClipDataset):
    """Spread camera openings along a panorama, giving longer recordings more sampling slots."""

    def __init__(
        self, name: str, count: int, original: PretrainConfig, settings: StageTwoConfig, encoder: EncoderConfig
    ) -> None:
        """
        Give longer recordings more sampling slots.

        @param: name - Panorama source name. (str)
        @param: count - Requested sampling slots. (int)
        @param: original - Pretraining dataset configuration. (PretrainConfig)
        @param: settings - Turn geometry and source selection. (StageTwoConfig)
        @param: encoder - Clip shape and sampling rates. (EncoderConfig)

        Returns:
            None

        Raises:
            ValueError: If no usable panoramas are available.
        """
        data = settings.data
        self.settings = settings
        examples = []
        durations = []
        minimum = (encoder.total_frames + 1) / encoder.video_rate
        if name == "sphere360":
            source = original.data.sources[name]
            assert source.media and source.ambisonic and original.data.durations
            table = pd.read_parquet(Path(original.data.durations) / "sphere360_train.parquet")
            for row in table.itertuples():
                if row.duration > minimum and not any(token in row.key for token in data.held_out_media_tokens):
                    examples.append(
                        AVExample(
                            source.media.format(key=row.key), name, ambisonic_path=source.ambisonic.format(key=row.key)
                        )
                    )
                    durations.append(row.duration - minimum)
        else:
            assert data.panorama_media is not None
            recordings = choose_recordings(
                data.panorama_media, "train", data.panorama_recordings["train"], settings.fit.seed
            )
            for recording in recordings:
                camera, audio = open_panorama(recording.video, recording.audio, encoder.sample_rate)
                duration = min(camera.metadata.end_stream_seconds, float(audio.metadata.duration_seconds))
                if duration > minimum:
                    examples.append(AVExample(str(recording.video), name, ambisonic_path=str(recording.audio)))
                    durations.append(duration - minimum)
        if not examples:
            raise ValueError(f"No usable panoramas in {name}")
        boundaries = np.cumsum(durations)
        self.ends = np.rint(boundaries * count / boundaries[-1]).astype(np.int64)
        config = original.data.model_copy(update={"clips": count, "seed": settings.fit.seed})
        super().__init__(examples, config, encoder)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """
        Pick a time and heading within the selected slot.

        @param: index - Sampling slot in the recording timeline. (int)

        Returns:
            dict[str, Tensor] - Three branches with synchronized audio and camera movement.

        Raises:
            RuntimeError: If no panoramic window could be decoded.
        """
        config = self.encoder
        horizon = self.settings.data.forecast_steps / config.video_rate
        for attempt in range(self.config.attempts):
            position = index + attempt * 7919
            slot = position % len(self)
            recording = int(self.ends.searchsorted(slot, side="right"))
            first = int(self.ends[recording - 1]) if recording else 0
            example = self.examples[recording]
            random = np.random.default_rng([self.settings.fit.seed, position])
            fraction = (slot - first + random.random()) / (self.ends[recording] - first)
            try:
                assert example.ambisonic_path is not None
                camera, audio = open_panorama(example.media_path, example.ambisonic_path, config.sample_rate)
                begin = max(
                    float(camera.metadata.begin_stream_seconds or 0), float(audio.metadata.begin_stream_seconds or 0)
                )
                end = min(camera.metadata.end_stream_seconds, float(audio.metadata.duration_seconds))
                if begin + (config.total_frames + 1) / config.video_rate >= end:
                    continue
                earliest = begin + config.context_frames / config.video_rate
                cutoff = float(earliest + fraction * (end - horizon - earliest))
                row = TurnWindow(cutoff, float(random.uniform(-180, 180)))
                direction = float(random.uniform(*self.settings.data.training_turn_degrees))
                return panorama_clip(row, camera, audio, config, direction, self.settings)
            except (RuntimeError, ValueError, IndexError, OSError):
                continue
        raise RuntimeError(f"No readable panoramic clip after {self.config.attempts} examples")


class PanoramaSource(Dataset[dict[str, Tensor]]):
    """Sample turns around isolated sound events with annotated positions.

    Training examples include the alternative camera views. Opening-only examples carry the final target
    angles so the actor can be scored without seeing those views.
    """

    def __init__(
        self, split: str, encoder: EncoderConfig, settings: StageTwoConfig, *, opening_only: bool = False
    ) -> None:
        """
        Find events with room for the full turn.

        @param: split - Recording partition. (str)
        @param: encoder - Observation length and sample rates. (EncoderConfig)
        @param: settings - Event selection rules and camera geometry. (StageTwoConfig)
        @param: opening_only - Return only observations and target angles. (bool)

        Returns:
            None

        Raises:
            ValueError: If media is missing, the turn exceeds the forecast or no eligible events
                remain.
        """
        data = settings.data
        root = data.panorama_media
        if root is None:
            raise ValueError("Set data.panorama_media to the STARSS23 directory.")
        count = data.panorama_recordings[split]
        if data.turn_steps > data.forecast_steps:
            raise ValueError("The annotated turn endpoint must fit within the forecast.")
        self.settings = settings
        self.config = encoder
        self.opening_only = opening_only
        recordings = choose_recordings(root, split, count, settings.fit.seed)
        rooms = {name: index for index, name in enumerate(sorted({entry.group for entry in recordings}))}
        random = np.random.default_rng(settings.fit.seed)
        rate = self.config.video_rate
        self.cases: list[tuple[StarssRecording, SourceWindow, float, int]] = []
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
                self.cases.append((recording, row, direction, rooms[recording.group]))
        if not self.cases:
            raise ValueError(f"No stable STARSS23 cues with sufficient context and forecast time for {split}.")

    def __len__(self) -> int:
        """
        Number of selected views.

        Returns:
            int - Number of selected annotated cases.
        """
        return len(self.cases)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """
        Render a case and include target angles for opening-only samples.

        @param: index - Index of the annotated camera opening. (int)

        Returns:
            dict[str, Tensor] - Observed clip and target angles or the full set of turn branches.
        """
        recording, row, direction, group = self.cases[index]
        camera, audio = open_panorama(recording.video, recording.audio, self.config.sample_rate)
        clip = panorama_clip(row, camera, audio, self.config, direction, self.settings, opening_only=self.opening_only)
        if self.opening_only:
            clip["endpoint"] = torch.tensor([row.endpoint_bearing, row.endpoint_elevation], dtype=torch.float32)
        clip["room"] = torch.tensor(group)
        return clip


def load_sounds(path: Path, sample_rate: int) -> tuple[NDArray[np.float32], ...]:
    """
    Load non-silent WAVs as mono.

    @param: path - Directory containing WAV clips. (Path)
    @param: sample_rate - Requested audio rate in Hz. (int)

    Returns:
        tuple[NDArray[np.float32], ...] - Non-silent mono waveforms.

    Raises:
        ValueError: If no usable waveform was found.
    """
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
) -> dict[str, Tensor]:
    """
    Render three camera paths through the same simulated scene.

    The run seed and scene index fix the room, sound and source position. All branches share the observed
    audio, even where interpolation toward the first turn would otherwise change it.

    @param: scene_index - Scene index combined with the run seed. (int)
    @param: sounds - Pool of mono source recordings. (tuple[NDArray[np.float32], ...])
    @param: config - Image dimensions and sample rates. (EncoderConfig)
    @param: settings - Camera motion, acoustics and run seed. (StageTwoConfig)

    Returns:
        dict[str, Tensor] - Frames, waveforms and angular increments for three matched branches.
    """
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
    samples_per_frame = config.samples_per_frame
    cue = sounds[int(random.integers(len(sounds)))]
    cue = np.roll(cue, int(random.integers(len(cue))))
    stereo = torch.stack(
        [
            render_stereo(cue, pose, bearing, config.sample_rate, samples_per_frame, settings.data.acoustics)
            for pose in headings
        ]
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
        "actions": torch.tensor(commands[..., None], dtype=torch.float32),
    }


class SyntheticSource(Dataset[dict[str, Tensor]]):
    """Seeded synthetic scenes."""

    def __init__(self, settings: StageTwoConfig, encoder: EncoderConfig) -> None:
        """
        Load the sounds once.

        @param: settings - Scene count, sound directory and camera settings. (StageTwoConfig)
        @param: encoder - Image dimensions and sampling rates. (EncoderConfig)

        Returns:
            None

        Raises:
            ValueError: If scene count or source audio is missing.
        """
        data = settings.data
        if data.synthetic_scenes is None or data.synthetic_sounds is None:
            raise ValueError("Configure the synthetic scene count and sounds.")
        self.count = data.synthetic_scenes
        self.settings, self.encoder = settings, encoder
        self.sounds = load_sounds(data.synthetic_sounds, encoder.sample_rate)

    def __len__(self) -> int:
        """
        Number of scenes to render.

        Returns:
            int - Configured number of simulated scenes.
        """
        return self.count

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """
        Render the scene for this seed and index.

        @param: index - Scene index used to derive the random seed. (int)

        Returns:
            dict[str, Tensor] - Matched left, hold and right clips.
        """
        return synthetic_scene(index, self.sounds, self.encoder, self.settings)


def raw_source(name: str, settings: StageTwoConfig, original: PretrainConfig) -> Dataset[dict[str, Tensor]]:
    """
    Pick the dataset or simulator by name.

    @param: name - Configured source identifier. (str)
    @param: settings - Fine-tuning source and turn settings. (StageTwoConfig)
    @param: original - Pretraining configuration for the base checkpoint. (PretrainConfig)

    Returns:
        Dataset[dict[str, Tensor]] - Source dataset before control padding.

    Raises:
        ValueError: If the requested controlled source is unknown.
    """
    encoder = settings.data.encoder_for_forecast(original.encoder)
    if name == "sphere360" or (name == "panorama-train" and name in settings.data.source_clips):
        return TimelineSource(name, settings.data.source_clips[name], original, settings, encoder)
    if name.startswith("panorama-"):
        return PanoramaSource(name.removeprefix("panorama-"), encoder, settings)
    if name == "synthetic":
        return SyntheticSource(settings, encoder)
    if name in ("opencs2", "opencs2-test", "opencs2-validation"):
        return GameSource(
            name.partition("-")[2] or "train", settings.data.source_clips.get(name), original, settings, encoder
        )
    count = settings.data.source_clips[name]
    if name not in settings.fit.observational_sources:
        raise ValueError(f"Unrecognized controlled source {name}")
    return MediaSource(name, count, original, settings, encoder)


class StageTwoSource(Dataset[dict[str, Tensor]]):
    """Give single clips and three-way turns the same branch and control axes.

    A source with unknown actions needs a validity flag so its zero-filled controls remain distinguishable
    from a stationary camera.
    """

    def __init__(self, name: str, settings: StageTwoConfig) -> None:
        """
        Require a validity bit for unknown controls.

        @param: name - Source name from the run configuration. (str)
        @param: settings - Base checkpoint, data settings and control layout. (StageTwoConfig)

        Returns:
            None

        Raises:
            ValueError: If unknown actions have no validity flag.
        """
        original = PretrainConfig.from_checkpoint(settings.fit.checkpoint)
        self.samples = raw_source(name, settings, original)
        self.known = name not in settings.fit.observational_sources
        self.controls = settings.fit.recorded_controls
        if not self.known and not self.controls.validity_flag:
            raise ValueError("Observational sources require control validity flags.")

    def __len__(self) -> int:
        """
        Count scenes before splitting into branches.

        Returns:
            int - Number of source examples before expanding turns.
        """
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """
        Add the branch axis if needed and pad the controls.

        When present, the first control value marks whether the action is known. This distinguishes a
        recorded hold from footage with no controls.

        @param: index - Source example to convert. (int)

        Returns:
            dict[str, Tensor] - Frames, waveform and padded actions with a leading branch axis, plus room
            ID when available.

        Raises:
            ValueError: If a source supplies more controls than the model accepts.
        """
        clip = self.samples[index]
        frames, waveform, actions = clip["frames"], clip["waveform"], clip["actions"]
        if frames.ndim == 4:
            frames, waveform, actions = frames[None], waveform[None], actions[None]
        width = self.controls.buttons + len(self.controls.axis_scales)
        if actions.shape[-1] > width:
            raise ValueError(f"Expected at most {width} control axes, got {actions.shape[-1]}.")
        packed = pad(actions, (int(self.controls.validity_flag), width - actions.shape[-1]))
        if self.controls.validity_flag:
            # Zero with a valid flag means hold still. Zero without the flag means the action is unknown.
            packed[..., 0] = self.known
        batch = {"frames": frames, "waveform": waveform, "actions": packed}
        if "room" in clip:
            batch["room"] = clip["room"]
        return batch


def command_line() -> None:
    """
    Print the dataset size and shapes for one sample.

    Returns:
        None - The sample summary is printed to standard output.
    """
    parser = argparse.ArgumentParser(description="Inspect a raw Stage 2 episode before encoding.")
    parser.add_argument("config", type=Path)
    parser.add_argument("--index", type=int, default=0)
    commands = parser.add_subparsers(dest="kind", required=True)
    panorama = commands.add_parser("panorama")
    panorama.add_argument("split", choices=("train", "validation", "test"))
    media = commands.add_parser("media")
    media.add_argument("source")
    commands.add_parser("synthetic").set_defaults(source="synthetic")
    args = parser.parse_args()
    settings = StageTwoConfig.model_validate(load_run_settings(args.config, []))
    name = f"panorama-{args.split}" if args.kind == "panorama" else args.source
    dataset = StageTwoSource(name, settings)
    print(name, len(dataset), {key: tuple(value.shape) for key, value in dataset[args.index].items()})


if __name__ == "__main__":
    command_line()
