import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class TurnWindow:
    cutoff: float
    heading: float


@dataclass(frozen=True)
class SourceWindow(TurnWindow):
    endpoint_bearing: float
    endpoint_elevation: float


@dataclass(frozen=True)
class StarssRecording:
    metadata: Path
    video: Path
    audio: Path
    group: str
    split: str


def evaluation_names(root: Path) -> dict[str, Path]:
    with (root / "metadata_eval_map_to_original_filenames.txt").open() as mapping:
        return {
            f"mix{int(row[0]):03d}": Path(row[1].strip())
            for row in csv.reader(mapping)
            if len(row) >= 2 and row[0].strip().isdigit()
        }


def media_files(root: Path, split: str, kind: str, suffix: str) -> dict[str, Path]:
    partition = "eval" if split == "test" else "dev"
    folders = (root / f"{kind}_{partition}", root / split)
    return {
        path.stem: path for folder in folders for path in folder.rglob(f"*{suffix}") if not path.name.startswith("._")
    }


def choose_recordings(root: Path, split: str, count: int, seed: int) -> list[StarssRecording]:
    if split == "test":
        metadata = (root / "metadata_eval").glob("*.csv")
        originals = evaluation_names(root)
    else:
        tag = "train" if split == "train" else "test"
        metadata = (root / "metadata_dev").glob(f"dev-{tag}-*/*.csv")
        originals = {}
    videos = media_files(root, split, "video", ".mp4")
    audio = media_files(root, split, "foa", ".wav")
    rooms: dict[str, list[StarssRecording]] = defaultdict(list)
    for path in sorted(metadata):
        key = path.stem
        if key not in videos or key not in audio or key.startswith("fold3_room21_mix"):
            continue
        original = originals[key] if split == "test" else path
        site = original.parent.name.split("-")[-1]
        room = original.stem.split("_mix")[0].split("_", 1)[-1]
        group = f"{site}/{room}"
        rooms[group].append(StarssRecording(path, videos[key], audio[key], group, split))
    if not rooms:
        raise ValueError(f"No STARSS23 {split} CSVs with matching MP4 and FOA WAV files under {root}.")
    random = np.random.default_rng(seed)
    for recordings in rooms.values():
        random.shuffle(recordings)
    groups = list(rooms)
    random.shuffle(groups)
    selected = []
    for index in range(max(map(len, rooms.values()))):
        for group in groups:
            if index < len(rooms[group]):
                selected.append(rooms[group][index])
                if len(selected) == count:
                    return selected
    return selected


def angle(degrees: float) -> float:
    return (degrees + 180) % 360 - 180


def starss_windows(
    recording: StarssRecording,
    earliest: float,
    latest: float,
    turn_seconds: float,
    spacing: float,
    budget: int,
    random: np.random.Generator,
) -> list[SourceWindow]:
    """STARSS23 annotations use 100 ms ticks and positive azimuth to the left."""
    points: dict[int, list[tuple[int, int, float, float]]] = defaultdict(list)
    with recording.metadata.open() as annotations:
        for row in csv.reader(annotations):
            if len(row) >= 5:
                frame, event, identity, azimuth, elevation = row[:5]
                points[int(frame)].append((int(event), int(identity), -float(azimuth), float(elevation)))
    turn_ticks = round(turn_seconds * 10)
    if not np.isclose(turn_ticks, turn_seconds * 10):
        raise ValueError("The turn endpoint must align with a STARSS23 annotation tick.")
    anchors = []
    for frame, events in points.items():
        if len(events) != 1 or not earliest <= frame / 10 < latest:
            continue
        event, identity, bearing, altitude = events[0]
        if abs(altitude) > 25:
            continue
        neighborhood = (points.get(tick, []) for tick in range(frame - 4, frame + turn_ticks + 1))
        if all(
            len(current) == 1 and current[0][:2] == (event, identity) and abs(angle(current[0][2] - bearing)) <= 15
            for current in neighborhood
        ):
            anchors.append((frame, bearing))
    random.shuffle(anchors)
    cuts: list[tuple[int, float]] = []
    for anchor in anchors:
        if all(abs(anchor[0] - other[0]) >= 10 * spacing for other in cuts):
            cuts.append(anchor)
        if len(cuts) == budget:
            break
    windows = []
    for frame, bearing in sorted(cuts):
        offsets = (-random.uniform(51, 76), random.uniform(-17, 17), random.uniform(51, 76))
        if recording.split != "test":
            offsets = (random.choice(offsets),)
        for offset in offsets:
            heading = angle(bearing - float(offset))
            endpoint = points[frame + turn_ticks][0]
            windows.append(SourceWindow(frame / 10, heading, angle(endpoint[2] - heading), endpoint[3]))
    return windows
