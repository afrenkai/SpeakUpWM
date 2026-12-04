import argparse
import io
import json
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from einops import rearrange
from numpy.typing import NDArray
from pyarrow import parquet
from torch import Tensor
from torch.nn.functional import pad
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchcodec.transforms import Resize
from configs.loading import load_run_settings
from configs.schema import DatasetConfig, EncoderConfig, PretrainConfig
from models.encoders import JointEncoder
from stage1.clips import AVExample, ClipDataset, key_examples, read_shard_span
from stage2.configs.schema import OpenCS2MouseConfig, StageTwoConfig, SyntheticAcousticsConfig
from stage2.data.latents import LatentCacheDataset, LatentShardWriter, encode_controlled_clip, game_controls
from stage2.data.panoramic_turn import TurnWindow, perspective, rotate_foa
from stage2.data.synthetic import render_stereo, render_view


@dataclass(frozen=True)
class GameClip:
    cache: LatentCacheDataset
    index: int
    match: str


def game_cache_matches(root: Path) -> Iterator[tuple[Path, pd.Series]]:
    for folder in sorted(root.glob("opencs2_*")):
        if not folder.name.endswith("_swapped"):
            labels = pd.read_parquet(folder / "windows.parquet", columns=["media_id"])
            yield folder, labels.media_id.str.split("-", n=1).str[0]


def cached_game_clips(root: Path) -> list[GameClip]:
    clips = []
    for folder, matches in game_cache_matches(root):
        dataset = LatentCacheDataset(folder)
        clips.extend(GameClip(dataset, index, match) for index, match in matches.items())
    return clips


def game_action(controls: Tensor, context: int, settings: StageTwoConfig) -> int | None:
    future = controls[context:]
    total = float(future.sum())
    if float(future.abs().sum()) <= settings.data.game_hold_degrees:
        return 1
    if abs(total) >= settings.data.game_turn_degrees:
        return 0 if total < 0 else 2
    return None


def cached_game_rows(
    entries: list[GameClip], context: int, stop: int, maximum: int, settings: StageTwoConfig
) -> Iterator[dict[str, Tensor]]:
    mouse = OpenCS2MouseConfig()
    random = np.random.default_rng(settings.fit.seed)
    counts = [0, 0, 0]
    groups: dict[tuple[str, int], int] = defaultdict(int)
    match_ids = {name: index for index, name in enumerate(sorted({entry.match for entry in entries}))}
    window = slice(0, stop)
    for index in random.permutation(len(entries)):
        entry = entries[int(index)]
        actions = entry.cache.read_tensor(entry.index, "actions", window)
        camera_degrees = actions[:, mouse.mouse_axis].float() * mouse.degrees_per_count
        action = game_action(camera_degrees, context, settings)
        if action is None or counts[action] >= maximum or groups[entry.match, action] >= 3:
            continue
        counts[action] += 1
        groups[entry.match, action] += 1
        camera_degrees[0] = 0
        yield {
            "video": entry.cache.read_tensor(entry.index, "video", window).half()[None],
            "audio": entry.cache.read_tensor(entry.index, "audio", window).half()[None],
            "actions": camera_degrees[None, :, None],
            "group": torch.tensor([[match_ids[entry.match]]]),
            "action": torch.tensor([[action]]),
        }
        if all(count >= maximum for count in counts):
            break
    if not all(counts):
        raise ValueError(f"Game controls require examples in all three action strata. Found {counts}.")
    print(f"Game rows by left, hold, right: {counts}.", flush=True)


def stage_game(root: Path, output: Path, encoder: EncoderConfig, settings: StageTwoConfig) -> None:
    held_out = settings.data.held_out_game_match
    evaluation = [entry for entry in cached_game_clips(root / "cues") if entry.match != held_out]
    reserved = sorted({entry.match for entry in evaluation})
    random = np.random.default_rng(settings.fit.seed)
    random.shuffle(reserved)
    validation = set(reserved[: len(reserved) // 2])
    reserved_set = set(reserved) | {held_out}
    selections = {
        "train": [entry for entry in cached_game_clips(root / "cues_train") if entry.match not in reserved_set],
        "validation": [entry for entry in evaluation if entry.match in validation],
        "test": [entry for entry in evaluation if entry.match not in validation],
    }
    for split, entries in selections.items():
        writer = LatentShardWriter(output / f"game-{split}")
        for values in cached_game_rows(
            entries,
            encoder.context_frames,
            encoder.context_frames + settings.data.forecast_steps,
            settings.data.game_clips_per_stratum[split],
            settings,
        ):
            writer.append(values)
        writer.flush()
        print(f"Game {split}: {writer.written} clips.", flush=True)


def open_panorama(video: str | Path, waveform: str | Path, rate: int) -> tuple[VideoDecoder, AudioDecoder]:
    camera = VideoDecoder(video, seek_mode="exact", transforms=[Resize((360, 720))])
    audio = AudioDecoder(waveform, sample_rate=rate)
    return camera, audio


@torch.inference_mode()
def panorama_rows(
    row: TurnWindow,
    camera: VideoDecoder,
    audio: AudioDecoder,
    encoder: JointEncoder,
    direction: float,
    group: int,
    settings: StageTwoConfig,
    device: torch.device,
) -> dict[str, Tensor]:
    config = encoder.config
    rate = config.video_rate
    context, future = config.context_frames, settings.data.forecast_steps
    count = context + future
    step_samples = config.sample_rate // rate
    start = row.cutoff - context / rate
    timestamps = [start + (step + 1) / rate for step in range(count)]
    media = camera.get_frames_played_at(seconds=timestamps).data.to(device)
    waveform = audio.get_samples_played_in_range(start_seconds=start, stop_seconds=timestamps[-1]).data
    samples = count * step_samples
    if waveform.shape[0] != 4 or abs(waveform.shape[-1] - samples) > 1:
        raise ValueError("The panorama needs one aligned four-channel audio window.")
    padded = pad(waveform, (0, samples - waveform.shape[-1]))
    commands = torch.tensor([-direction, 0, direction], device=device)
    fractions = (torch.arange(1, future + 1, device=device) / settings.data.turn_steps).clamp(max=1)
    future_headings = row.heading + commands[:, None] * fractions
    opening = perspective(
        media[:context],
        media.new_full((context,), row.heading, dtype=torch.float32),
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
    source = rearrange(padded.to(device), "channel (time sample) -> time channel sample", time=count)
    waveforms = rotate_foa(source.repeat(len(commands), 1, 1), trajectories.flatten())
    waveforms[:, 2:] = 0
    stereo = rearrange(waveforms, "(branch time) channel sample -> branch channel (time sample)", branch=len(commands))
    with torch.autocast(device.type, dtype=torch.bfloat16):
        observed, targets = (
            torch.cat([encoder.encode_video(part[None])[0] for part in views.split(8)])
            for views in (opening, future_views)
        )
        targets = rearrange(targets, "(branch time) patch feature -> branch time patch feature", branch=len(commands))
        raw_audio = encoder.encode_audio(stereo).half().cpu()
    increments = torch.diff(trajectories, dim=1, prepend=trajectories[:, :1])
    values = {
        "video": torch.cat((observed[None].expand(len(commands), -1, -1, -1), targets), dim=1).half().cpu(),
        "audio": raw_audio,
        "actions": increments[..., None].float().cpu(),
        "group": torch.full((len(commands), 1), group, dtype=torch.int64),
    }
    if row.source is not None:
        values["bearing"] = torch.full((len(commands), 1), row.source - row.heading)
    return values


def stage_panorama(
    root: Path,
    labels: Path,
    output: Path,
    config: EncoderConfig,
    settings: StageTwoConfig,
    split: str,
    part: int,
    parts: int,
) -> None:
    random = np.random.default_rng(settings.fit.seed)
    all_rows = [TurnWindow(**row) for row in json.loads((labels / f"starss23-{split}.json").read_text())]
    rooms = {name: index for index, name in enumerate(sorted({row.group for row in all_rows}))}
    by_recording: dict[str, dict[float, list[TurnWindow]]] = defaultdict(lambda: defaultdict(list))
    for row in all_rows:
        if row.source is not None and row.cutoff >= config.context_frames / config.video_rate:
            by_recording[row.recording][row.cutoff].append(row)
    folder = f"panorama-{split}" if parts == 1 else f"panorama-{split}-{part}"
    writer = LatentShardWriter(output / folder)
    device = torch.device("cuda")
    encoder = JointEncoder(config).to(device).eval()
    horizon = settings.data.forecast_steps / config.video_rate
    budget = settings.data.cases_per_recording[split]
    for recording in sorted(by_recording)[part::parts] if parts > 1 else by_recording:
        trials = by_recording[recording]
        times = sorted(trials)
        random.shuffle(times)
        folder = root / trials[times[0]][0].split
        camera, audio = open_panorama(folder / f"{recording}.mp4", folder / f"{recording}.wav", config.sample_rate)
        end = min(camera.metadata.end_stream_seconds, float(audio.metadata.duration_seconds))
        cutoffs = islice((time for time in times if time + horizon < end), budget)
        used = 0
        for used, time in enumerate(cutoffs, start=1):
            headings = trials[time]
            selected = headings if split == "test" else [headings[int(random.integers(len(headings)))]]
            direction = (
                float(random.uniform(*settings.data.training_turn_degrees))
                if split == "train"
                else settings.data.evaluation_turn_degrees
            )
            for row in selected:
                writer.append(panorama_rows(row, camera, audio, encoder, direction, rooms[row.group], settings, device))
        if used:
            print(f"{split} {recording}: {used} cutoffs.", flush=True)
    writer.flush()
    if not writer.written:
        raise ValueError(f"No real panorama clips were available for {split}.")
    print(f"Panorama {split}: {writer.written} trajectories.", flush=True)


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


def game_media_rows(
    original: PretrainConfig, settings: StageTwoConfig, encoder: JointEncoder, args: argparse.Namespace
) -> Iterator[dict[str, Tensor]]:
    source = original.data.sources["opencs2"]
    split = args.source.removeprefix("opencs2-") if args.source.startswith("opencs2-") else "train"
    keys = Path(source.splits.format(split=split)).read_text().split()
    allowed = [key for key in keys if key.split("-", 1)[0] != settings.data.held_out_game_match]
    if split == "train":
        reserved = {match for folder, matches in game_cache_matches(args.game_cache / "cues") for match in matches}
        for evaluation in ("validation", "test") if args.full_gameplay_controls else ("test",):
            evaluation_keys = Path(source.splits.format(split=evaluation)).read_text().split()
            reserved.update(key.split("-", 1)[0] for key in evaluation_keys)
        allowed = [key for key in allowed if key.split("-", 1)[0] not in reserved]
    table = pd.read_parquet(
        source.samples,
        columns=["media_id", "duration_s", "shard_path", "mp4_offset", "mp4_size", "ticks_offset", "ticks_size"],
    )
    config = encoder.config
    seconds = (config.total_frames + 1) / config.video_rate
    table = table[table.media_id.isin(allowed) & (table.duration_s > seconds) & (table.ticks_size > 0)]
    table = table.drop_duplicates("media_id").sample(frac=1, random_state=settings.fit.seed)
    if args.full_gameplay_controls:
        matches = {
            match: index for index, match in enumerate(sorted({media_id.split("-", 1)[0] for media_id in allowed}))
        }
    dataset = ClipDataset([], original.data.model_copy(update={"mirror_probability": 0}), config)
    random = np.random.default_rng([settings.fit.seed, args.part])
    device = next(encoder.parameters()).device
    for row in table.iloc[args.part :: args.parts].itertuples():
        media = f"{source.root}/{row.shard_path}"
        raw = read_shard_span(media, row.ticks_offset, row.ticks_size)
        ticks = parquet.read_table(io.BytesIO(raw), columns=["t", "active", "delta_pitch", "delta_yaw", "is_alive"])
        stop = min(float(row.duration_s) - seconds, float(ticks["t"][-1].as_py()) - seconds)
        if stop <= 0:
            continue
        start = float(random.uniform(0, stop))
        controls = game_controls(
            ticks,
            start,
            config.total_frames,
            config.video_rate,
            settings.data.minimum_game_ticks,
            args.full_gameplay_controls,
        )
        if controls is None:
            continue
        example = AVExample(media, "opencs2", media_span=(row.mp4_offset, row.mp4_size))
        clip = dataset.sample(example, torch.Generator(), start=start)
        if clip is None:
            continue
        values = encode_controlled_clip(clip, controls, encoder, device)
        if args.full_gameplay_controls:
            values["group"] = torch.tensor([[matches[row.media_id.split("-", 1)[0]]]])
        yield values


def panorama_media_rows(
    examples: Iterable[tuple[int, AVExample]],
    settings: StageTwoConfig,
    encoder: JointEncoder,
    random: np.random.Generator,
) -> Iterator[dict[str, Tensor]]:
    device = next(encoder.parameters()).device
    config = encoder.config
    for index, example in examples:
        if example.ambisonic_path is None:
            continue
        try:
            camera, audio = open_panorama(example.media_path, example.ambisonic_path, config.sample_rate)
            begin = max(
                float(camera.metadata.begin_stream_seconds or 0), float(audio.metadata.begin_stream_seconds or 0)
            )
            end = min(camera.metadata.end_stream_seconds, float(audio.metadata.duration_seconds))
            if begin + (config.total_frames + 1) / config.video_rate >= end:
                continue
            cutoff = float(
                random.uniform(
                    begin + config.context_frames / config.video_rate,
                    end - settings.data.forecast_steps / config.video_rate,
                )
            )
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
            direction = float(random.uniform(*settings.data.training_turn_degrees))
            yield panorama_rows(row, camera, audio, encoder, direction, index, settings, device)
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, ValueError, IndexError, OSError) as error:
            print(f"Skipped {example.media_path}: {error}", flush=True)


def media_rows(
    original: PretrainConfig, settings: StageTwoConfig, encoder: JointEncoder, args: argparse.Namespace
) -> Iterator[dict[str, Tensor]]:
    random = np.random.default_rng(settings.fit.seed)
    examples = source_examples(args.source, original.data, encoder.config, settings.data.source_catalogs)
    partition = random.permutation(len(examples))[args.part :: args.parts]
    ordered = ((int(index), examples[index]) for index in partition)
    selected = (
        (index, example)
        for index, example in ordered
        if not any(token in example.media_path for token in settings.data.held_out_media_tokens)
    )
    if args.source == "sphere360":
        yield from panorama_media_rows(selected, settings, encoder, random)
        return
    dataset = ClipDataset(examples, original.data.model_copy(update={"mirror_probability": 0}), encoder.config)
    device = next(encoder.parameters()).device
    actions = torch.zeros(encoder.config.total_frames, 1)
    for index, example in selected:
        clip = dataset.sample(example, dataset.generator(index))
        if clip is not None:
            yield encode_controlled_clip(clip, actions, encoder, device)


def stage_media(args: argparse.Namespace, settings: StageTwoConfig) -> None:
    if settings.data.source_clips is None or not 0 <= args.part < args.parts:
        raise ValueError("Configure the source budgets and a valid data partition.")
    original = PretrainConfig.from_checkpoint(settings.fit.checkpoint)
    encoder = JointEncoder(settings.data.encoder_for_forecast(original.encoder)).cuda().eval()
    clips_per_part, remainder = divmod(settings.data.source_clips[args.source], args.parts)
    count = clips_per_part + int(args.part < remainder)
    name = f"{args.source}-{args.part}" if args.parts > 1 else args.source
    writer = LatentShardWriter(args.output / name)
    rows = game_media_rows if args.source in ("opencs2", "opencs2-validation", "opencs2-test") else media_rows
    for index, values in enumerate(islice(rows(original, settings, encoder, args), count), start=1):
        writer.append(values)
        if index % 100 == 0:
            print(f"{name}: {index}/{count} source clips.", flush=True)
    writer.flush()
    if writer.written == 0:
        raise ValueError(f"No usable source clips in {name}.")
    print(f"{name}: {writer.written} Stage 2 windows.", flush=True)


@torch.inference_mode()
def synthetic_scene(
    scene_index: int,
    sounds: list[NDArray[np.float32]],
    encoder: JointEncoder,
    settings: StageTwoConfig,
    acoustics: SyntheticAcousticsConfig,
) -> dict[str, Tensor]:
    config = encoder.config
    device = next(encoder.parameters()).device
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
    frames = rearrange(torch.from_numpy(pixels).to(device), "view h w c -> 1 view c h w")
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
    waveform = torch.cat((stereo, torch.zeros_like(stereo)), dim=1).to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        latent_views = encoder.encode_video(frames)[0]
        audio = encoder.encode_audio(waveform)
    indices = torch.as_tensor(inverse.reshape(headings.shape), device=device)
    commands = np.diff(headings, axis=1, prepend=headings[:, :1])
    return {
        "video": latent_views[indices].half().cpu(),
        "audio": audio.half().cpu(),
        "actions": torch.tensor(commands[..., None], dtype=torch.float32),
    }


def stage_synthetic(args: argparse.Namespace, settings: StageTwoConfig) -> None:
    if settings.data.synthetic_scenes is None or not 0 <= args.part < args.parts:
        raise ValueError("Configure a scene count and a valid synthetic data partition.")
    original = PretrainConfig.from_checkpoint(settings.fit.checkpoint)
    acoustics = SyntheticAcousticsConfig.model_validate(load_run_settings(args.acoustics, []))
    encoder = JointEncoder(original.encoder).cuda().eval()
    sounds = []
    for path in sorted(args.sounds.glob("*.wav")):
        signal = AudioDecoder(path, sample_rate=encoder.config.sample_rate, num_channels=1).get_all_samples().data[0]
        if signal.numel() and float(signal.square().mean()) > 1e-8:
            sounds.append(signal.numpy())
    if not sounds:
        raise ValueError(f"No usable audio in {args.sounds}.")
    writer = LatentShardWriter(args.output / f"synthetic-{args.part}")
    for index in range(args.part, settings.data.synthetic_scenes, args.parts):
        writer.append(synthetic_scene(index, sounds, encoder, settings, acoustics))
    writer.flush()
    print(f"Synthetic partition {args.part}: {writer.written} trajectories.", flush=True)


def command_line(arguments: list[str] | None = None) -> None:
    partition = argparse.ArgumentParser(add_help=False)
    partition.add_argument("--part", type=int, default=argparse.SUPPRESS)
    partition.add_argument("--parts", type=int, default=argparse.SUPPRESS)
    parser = argparse.ArgumentParser(description="Build Stage 2 latent caches.", parents=[partition])
    builders = parser.add_subparsers(dest="split", required=True)

    annotated = builders.add_parser("game", aliases=["train", "validation", "test"], parents=[partition])
    annotated.add_argument("media", type=Path)
    annotated.add_argument("labels", type=Path)
    annotated.add_argument("output", type=Path)
    annotated.add_argument("config", type=Path)

    media = builders.add_parser("media", parents=[partition])
    media.add_argument("config", type=Path)
    media.add_argument("output", type=Path)
    media.add_argument("game_cache", type=Path)
    media.add_argument("source")
    media.add_argument("--full-gameplay-controls", action="store_true")

    synthetic = builders.add_parser("synthetic", parents=[partition])
    synthetic.add_argument("config", type=Path)
    synthetic.add_argument("acoustics", type=Path)
    synthetic.add_argument("sounds", type=Path)
    synthetic.add_argument("output", type=Path)

    args = parser.parse_args(arguments, namespace=argparse.Namespace(part=0, parts=1))
    settings = StageTwoConfig.model_validate(load_run_settings(args.config, []))
    if args.split == "media":
        stage_media(args, settings)
        return
    if args.split == "synthetic":
        stage_synthetic(args, settings)
        return

    encoder = PretrainConfig.from_checkpoint(settings.fit.checkpoint).encoder
    if args.split == "game":
        stage_game(args.media, args.output, encoder, settings)
        return
    if not 0 <= args.part < args.parts or (args.parts > 1 and args.split != "train"):
        raise ValueError("Partition only the panorama training cache. Use parts numbered from zero.")
    stage_panorama(args.media, args.labels, args.output, encoder, settings, args.split, args.part, args.parts)


if __name__ == "__main__":
    command_line()
