import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from time import sleep
from zipfile import ZipFile
import fsspec
import numpy as np
import torch
from aiohttp import ClientError, ClientResponseError, ClientTimeout
from einops import rearrange
from safetensors.torch import save_file
from torch import Tensor, nn
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchcodec.transforms import Resize
from configs.loading import load_run_settings
from models.encoders import JointEncoder, read_encoders
from stage2.configs.schema import RecordedTurnConfig
from stage2.data.panoramic_turn import TurnWindow, perspective, rotate_foa, starss_windows
from stage2.models.real_turn import encode_audio_modes


@dataclass(frozen=True)
class StarssRecording:
    split: str
    group: str
    key: str
    metadata: str
    audio: str
    video: str


def choose_recordings(root: Path, settings: RecordedTurnConfig) -> list[StarssRecording]:
    evaluation_map = {}
    metadata = root / "metadata_eval_map_to_original_filenames.txt"
    with metadata.open() as source:
        for row in csv.reader(source):
            if row and row[0].strip().isdigit():
                evaluation_map[f"mix{int(row[0]):03d}"] = PurePosixPath(row[1].strip())
    outputs = []
    random = np.random.default_rng(settings.seed)
    for split, count in (
        ("train", settings.recordings[0]),
        ("validation", settings.recordings[1]),
        ("test", settings.recordings[2]),
    ):
        if split == "test":
            candidates = sorted((root / "metadata_eval").glob("*.csv"))
        else:
            tag = "train" if split == "train" else "test"
            candidates = sorted(
                path
                for path in (root / "metadata_dev").glob(f"dev-{tag}-*/*.csv")
                if not path.stem.startswith("fold3_room21_mix")
            )
        groups: dict[str, list[Path]] = {}
        by_path = {}
        for path in candidates:
            original = evaluation_map[path.stem] if split == "test" else path
            site = original.parent.name.split("-")[-1]
            room = original.stem.split("_mix")[0].split("_", 1)[-1]
            group = f"{site}/{room}"
            groups.setdefault(group, []).append(path)
            by_path[path] = group
        for paths in groups.values():
            random.shuffle(paths)
        names = list(groups)
        random.shuffle(names)
        ordered = [
            groups[name][index]
            for index in range(max(map(len, groups.values())))
            for name in names
            if index < len(groups[name])
        ]
        for path in ordered[:count]:
            relative = Path(split) / path.stem
            outputs.append(
                StarssRecording(
                    split,
                    by_path[path],
                    path.stem,
                    str(path.relative_to(root)),
                    str(relative.with_suffix(".wav")),
                    str(relative.with_suffix(".mp4")),
                )
            )
    return outputs


def stage_archive(
    root: Path,
    settings: RecordedTurnConfig,
    name: str,
    rows: list[StarssRecording],
    staged_archive: Path | None,
    shard: int = 0,
    shards: int = 1,
) -> None:
    address = f"https://zenodo.org/records/{settings.starss_record}/files/{name}.zip"
    media = "audio" if name.startswith("foa") else "video"
    suffix = ".wav" if media == "audio" else ".mp4"
    entries = [(row.key, root / (row.audio if media == "audio" else row.video)) for row in rows[shard::shards]]
    if all(path.is_file() for key, path in entries):
        return
    with ExitStack() as resources:
        stream = staged_archive or resources.enter_context(
            fsspec.open(address, "rb", block_size=2**20, client_kwargs={"timeout": ClientTimeout(total=75)})
        )
        archive = resources.enter_context(ZipFile(stream))
        members = {
            PurePosixPath(entry).stem: entry
            for entry in archive.namelist()
            if entry.endswith(suffix) and not entry.startswith("__MACOSX/")
        }
        entries.sort(key=lambda row: archive.getinfo(members[row[0]]).header_offset)
        pending = [(key, path) for key, path in entries if not path.is_file()]
        for index, (key, target) in enumerate(pending, start=1):
            target.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=target.parent) as scratch:
                staged = Path(scratch) / target.name
                with archive.open(members[key]) as source, staged.open("wb") as output:
                    if staged_archive is None:
                        # One range per compressed member body reduces requests to the archive host.
                        output.write(source.read())
                    else:
                        copyfileobj(source, output)
                staged.replace(target)
            if index == 1 or index % 8 == 0 or index == len(pending):
                print(f"{name} part {shard + 1}/{shards}: {index}/{len(pending)}", flush=True)


def stage_members(
    root: Path,
    settings: RecordedTurnConfig,
    name: str,
    rows: list[StarssRecording],
    archive_directory: Path | None,
    shard: int,
    shards: int,
) -> None:
    candidate = archive_directory / f"{name}.zip" if archive_directory is not None else None
    local_archive = candidate if candidate is not None and candidate.is_file() else None
    for attempt in range(1, 4):
        try:
            stage_archive(root, settings, name, rows, local_archive, shard, shards)
            return
        except (ClientError, TimeoutError) as error:
            status = error.status if isinstance(error, ClientResponseError) else type(error).__name__
            print(f"{name}: attempt {attempt} returned {status}", flush=True)
            if attempt == 3:
                raise
            delay = (
                error.headers.get("Retry-After", "") if isinstance(error, ClientResponseError) and error.headers else ""
            )
            sleep(max(10 * attempt, int(delay) if delay.isdigit() else 0))


def stage_starss23(root: Path, settings: RecordedTurnConfig, archive_directory: Path | None, train_only: bool) -> None:
    rows = choose_recordings(root, settings)
    if train_only:
        rows = [row for row in rows if row.split == "train"]
    archives = (("video_dev", 6), ("video_eval", 3), ("foa_dev", 1), ("foa_eval", 1))
    if train_only:
        archives = tuple((name, shards) for name, shards in archives if name.endswith("_dev"))
    with ThreadPoolExecutor(max_workers=sum(shards for name, shards in archives)) as workers:
        futures = [
            workers.submit(
                stage_members,
                root,
                settings,
                name,
                [row for row in rows if (row.split == "test") == name.endswith("_eval")],
                archive_directory,
                shard,
                shards if archive_directory is None else 1,
            )
            for name, shards in archives
            for shard in range(shards if archive_directory is None else 1)
        ]
        for future in as_completed(futures):
            future.result()
    if not train_only:
        with TemporaryDirectory(dir=root) as folder:
            manifest = Path(folder) / "recordings.json"
            manifest.write_text(json.dumps([asdict(row) for row in rows], indent=2))
            manifest.replace(root / manifest.name)
    print(f"Staged {len(rows)} full recordings", flush=True)


def decode_panorama(path: Path) -> VideoDecoder:
    return VideoDecoder(path, seek_mode="approximate", transforms=[Resize((360, 720))])


@torch.no_grad()
def cache_video(
    decoder: VideoDecoder,
    windows: list[TurnWindow],
    encoder: JointEncoder,
    normalizers: nn.ModuleDict,
    settings: RecordedTurnConfig,
    device: torch.device,
) -> Tensor:
    times = sorted({value for row in windows for value in (row.cutoff, row.cutoff + settings.future_seconds)})
    indices = {time: index for index, time in enumerate(times)}
    pixels = decoder.get_frames_played_at(seconds=times).data.to(device)
    offsets = torch.tensor((0.0, -settings.turn_degrees, 0.0, settings.turn_degrees), device=device)
    batches = []
    for start in range(0, len(windows), settings.batch_size):
        group = windows[start : start + settings.batch_size]
        image_ids = [[indices[row.cutoff], *([indices[row.cutoff + settings.future_seconds]] * 3)] for row in group]
        headings = torch.tensor([row.heading for row in group], device=device)[:, None] + offsets
        views = perspective(
            pixels[torch.tensor(image_ids, device=device).flatten()],
            headings.flatten(),
            encoder.config.image_size,
            settings.field_of_view,
        )
        frames = rearrange(views, "(b a) c h w -> b a c h w", a=len(offsets))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            batches.append(normalizers.video(encoder.encode_video(frames).float()).half().cpu())
    return torch.cat(batches)


@torch.no_grad()
def cache_audio(
    decoder: AudioDecoder,
    windows: list[TurnWindow],
    encoder: JointEncoder,
    normalizers: nn.ModuleDict,
    settings: RecordedTurnConfig,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    config = encoder.config
    samples_per_step = config.sample_rate // config.video_rate
    active_steps = round(settings.context_seconds * config.video_rate)
    active_samples = active_steps * samples_per_step
    samples = {}
    for cutoff in sorted({row.cutoff for row in windows}):
        segment = decoder.get_samples_played_in_range(
            start_seconds=cutoff - settings.context_seconds, stop_seconds=cutoff
        ).data
        if segment.shape[0] != 4 or abs(segment.shape[-1] - active_samples) > 1:
            raise ValueError("The recorded audio must supply a synchronized four-channel first-order segment.")
        bounded = segment.new_zeros(4, active_samples)
        bounded[:, : min(segment.shape[-1], active_samples)] = segment[:, :active_samples]
        samples[cutoff] = bounded
    output, raw = [], []
    for start in range(0, len(windows), settings.batch_size // 2):
        group = windows[start : start + settings.batch_size // 2]
        source = torch.stack([samples[row.cutoff] for row in group])
        rendered = rotate_foa(source, torch.tensor([row.heading for row in group]))
        # Raw acoustic baselines see the same virtual stereo channels as the learned readout.
        left, right = rendered[:, :2].unbind(dim=1)
        power_left, power_right = left.square().mean(dim=-1), right.square().mean(dim=-1)
        difference = (power_right + 1e-8).log() - (power_left + 1e-8).log()
        correlation = (left * right).mean(dim=-1) / (power_left * power_right + 1e-12).sqrt()
        raw.append(torch.stack((difference, correlation), dim=-1))
        output.append(encode_audio_modes(rendered, encoder, normalizers, device).half().cpu())
    return torch.cat(output), torch.cat(raw)


def shared_end(video: VideoDecoder, audio: AudioDecoder) -> float:
    duration = audio.metadata.duration_seconds
    if duration is None:
        raise ValueError("The audio file does not declare a duration.")
    return min(video.metadata.end_stream_seconds, (audio.metadata.begin_stream_seconds or 0) + duration)


def stage_starss(
    root: Path,
    output: Path,
    encoder: JointEncoder,
    normalizers: nn.ModuleDict,
    settings: RecordedTurnConfig,
    device: torch.device,
    train_only: bool,
) -> None:
    entries = (
        choose_recordings(root, settings)
        if train_only
        else [StarssRecording(**row) for row in json.loads((root / "recordings.json").read_text())]
    )
    rng = np.random.default_rng(settings.seed)
    failures = []
    for split in (("train",) if train_only else ("train", "validation", "test")):
        movies, contexts, waveform_features, rows = [], [], [], []
        for entry in (item for item in entries if item.split == split):
            try:
                video = decode_panorama(root / entry.video)
                audio = AudioDecoder(root / entry.audio, sample_rate=encoder.config.sample_rate)
                windows = starss_windows(
                    root / entry.metadata, entry.key, split, entry.group, shared_end(video, audio), settings, rng
                )
                if not windows:
                    failures.append({"recording": entry.key, "reason": "no stable annotated cue"})
                    continue
                movie = cache_video(video, windows, encoder, normalizers, settings, device)
                context, raw = cache_audio(audio, windows, encoder, normalizers, settings, device)
            except (RuntimeError, ValueError, IndexError) as error:
                failures.append({"recording": entry.key, "reason": str(error)})
                continue
            movies.append(movie)
            contexts.append(context)
            waveform_features.append(raw)
            rows.extend(asdict(window) for window in windows)
            if len(movies) % 8 == 0:
                print(f"STARSS23 {split}: {len(movies)} recordings, {len(rows)} views", flush=True)
        if not movies:
            raise RuntimeError(f"No STARSS23 recordings could be decoded for {split}: {failures}")
        save_file(
            {"video": torch.cat(movies), "audio": torch.cat(contexts), "waveform": torch.cat(waveform_features)},
            output / f"starss23-{split}.safetensors",
        )
        (output / f"starss23-{split}.json").write_text(json.dumps(rows, indent=2))
    (output / "starss23-exclusions.json").write_text(json.dumps(failures, indent=2))


def sphere_media(root: Path, key: str) -> Path | None:
    for extension in (".mkv", ".mp4", ".webm"):
        candidate = root / "video" / f"{key}{extension}"
        if candidate.is_file():
            return candidate
    return None


def stage_sphere(
    root: Path,
    output: Path,
    encoder: JointEncoder,
    normalizers: nn.ModuleDict,
    settings: RecordedTurnConfig,
    device: torch.device,
    train_only: bool,
) -> None:
    rng = np.random.default_rng(settings.seed)
    failures = []
    for split, count in (
        ("train", settings.sphere_recordings[0]),
        ("validation", settings.sphere_recordings[1]),
        ("test", settings.sphere_recordings[2]),
    ):
        if train_only and split != "train":
            continue
        keys = sorted((root / "splits" / "sphere360" / f"{split}.txt").read_text().split())
        rng.shuffle(keys)
        movies, rows = [], []
        for key in keys:
            path = sphere_media(root, key)
            if path is None:
                continue
            try:
                decoder = decode_panorama(path)
                if abs(decoder.metadata.width / decoder.metadata.height - 2) > 0.08:
                    continue
                begin = max(decoder.metadata.begin_stream_seconds or 0.0, 0.0)
                end = decoder.metadata.end_stream_seconds - settings.future_seconds - 0.12
                if end - begin < 1.0:
                    continue
                windows_per_clip = 1
                if split == "train":
                    windows_per_clip = min(
                        settings.sphere_training_windows, max(1, int((end - begin) / settings.minimum_spacing_seconds))
                    )
                bins = np.linspace(begin + 0.2, end, windows_per_clip + 1)
                windows = [
                    TurnWindow(
                        "sphere360",
                        split,
                        key,
                        key,
                        float(rng.uniform(bins[index], bins[index + 1])),
                        float(rng.uniform(-180, 180)),
                        None,
                        None,
                    )
                    for index in range(windows_per_clip)
                ]
                movies.append(cache_video(decoder, windows, encoder, normalizers, settings, device))
                rows.extend(asdict(window) for window in windows)
            except (RuntimeError, ValueError, IndexError) as error:
                failures.append({"recording": key, "reason": str(error)})
                continue
            if len(movies) == count:
                break
        if not movies:
            raise RuntimeError(f"No equirectangular Sphere360 recordings could be decoded for {split}")
        save_file({"video": torch.cat(movies)}, output / f"sphere360-{split}.safetensors")
        (output / f"sphere360-{split}.json").write_text(json.dumps(rows, indent=2))
        print(f"Sphere360 {split}: {len(movies)} recordings, {len(rows)} views", flush=True)
    (output / "sphere360-exclusions.json").write_text(json.dumps(failures, indent=2))


def command_line() -> None:
    parser = argparse.ArgumentParser(description="Stage recordings and encode views for the real turn benchmark.")
    commands = parser.add_subparsers(dest="command", required=True)
    downloads = commands.add_parser("starss23", help="Stage the STARSS23 recordings.")
    downloads.add_argument("root", type=Path)
    downloads.add_argument("config", type=Path)
    downloads.add_argument("--archives", type=Path)
    downloads.add_argument("--train-only", action="store_true")

    cache = commands.add_parser("cache", help="Encode recorded turns from STARSS23 or Sphere360.")
    cache.add_argument("checkpoint", type=Path)
    cache.add_argument("source", choices=("starss23", "sphere360"))
    cache.add_argument("data", type=Path)
    cache.add_argument("output", type=Path)
    cache.add_argument("config", type=Path)
    cache.add_argument("--train-only", action="store_true")

    args = parser.parse_args()
    settings = RecordedTurnConfig.model_validate(load_run_settings(args.config, []))
    if args.command == "starss23":
        stage_starss23(args.root, settings, args.archives, args.train_only)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        encoder, normalizers = read_encoders(args.checkpoint, device)
        args.output.mkdir(parents=True, exist_ok=True)
        builder = stage_starss if args.source == "starss23" else stage_sphere
        builder(args.data, args.output, encoder, normalizers, settings, device, args.train_only)


if __name__ == "__main__":
    command_line()
