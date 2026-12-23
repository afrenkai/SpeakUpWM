"""Select panoramic recordings and locate annotated sound events suitable for a camera turn."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class TurnWindow:
    """Cutoff in seconds and heading in degrees."""

    cutoff: float
    heading: float


@dataclass(frozen=True)
class SourceWindow(TurnWindow):
    """Opening cutoff and heading together with the target's final angles relative to that heading."""

    endpoint_bearing: float
    endpoint_elevation: float


@dataclass(frozen=True)
class StarssRecording:
    """Files and room ID for one recording."""

    metadata: Path
    video: Path
    audio: Path
    group: str
    split: str


def evaluation_names(root: Path) -> dict[str, Path]:
    """
    Map test IDs back to the original filenames.

    @param: root - Dataset root containing the evaluation metadata. (Path)

    Returns:
        dict[str, Path] - Evaluation IDs mapped to original recording paths.
    """
    with (root / "metadata_eval_map_to_original_filenames.txt").open() as mapping:
        return {
            f"mix{int(row[0]):03d}": Path(row[1].strip())
            for row in csv.reader(mapping)
            if len(row) >= 2 and row[0].strip().isdigit()
        }


def media_files(root: Path, split: str, kind: str, suffix: str) -> dict[str, Path]:
    """
    Index files by stem.

    @param: root - Recording root. (Path)
    @param: split - Dataset partition. (str)
    @param: kind - Media category to index. (str)
    @param: suffix - File extension to select. (str)

    Returns:
        dict[str, Path] - Recording stems mapped to matching paths.
    """
    partition = "eval" if split == "test" else "dev"
    folders = (root / f"{kind}_{partition}", root / split)
    return {
        path.stem: path for folder in folders for path in folder.rglob(f"*{suffix}") if not path.name.startswith("._")
    }


def choose_recordings(root: Path, split: str, count: int, seed: int) -> list[StarssRecording]:
    """
    Cycle through rooms with matching video, audio and labels.

    @param: root - Dataset root. (Path)
    @param: split - Recording partition. (str)
    @param: count - Requested recording count. (int)
    @param: seed - Seed for sampling rooms and recordings. (int)

    Returns:
        list[StarssRecording] - Recordings with matched media and annotations.

    Raises:
        ValueError: If no complete recordings were found for this split.
    """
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
    """
    Wrap an angle in degrees to the half-open interval [-180, 180).

    @param: degrees - Signed angle in degrees. (float)

    Returns:
        float - Equivalent angle from -180 inclusive to 180 exclusive.
    """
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
    """
    Find cutoffs where one source stays isolated through the end of the turn.

    Check the four annotation ticks before each cutoff as well as the turn itself. The source identity
    must stay fixed and its bearing must remain within 15 degrees of the cutoff bearing. Turn duration
    must align with the 10 Hz labels.

    @param: recording - Recording with event annotations. (StarssRecording)
    @param: earliest - Inclusive lower cutoff in seconds. (float)
    @param: latest - Exclusive upper cutoff in seconds. (float)
    @param: turn_seconds - Time from cutoff to the scored endpoint in seconds. (float)
    @param: spacing - Minimum separation between cutoffs in seconds. (float)
    @param: budget - Requested number of cases. (int)
    @param: random - Generator for selecting cutoffs and camera offsets. (np.random.Generator)

    Returns:
        list[SourceWindow] - Selected openings with source angles at the turn endpoint.

    Raises:
        ValueError: If the turn duration is not a whole number of annotation ticks.
    """
    points: dict[int, list[tuple[int, int, float, float]]] = defaultdict(list)
    with recording.metadata.open() as annotations:
        for row in csv.reader(annotations):
            if len(row) >= 5:
                frame, event, identity, azimuth, elevation = row[:5]
                # STARSS23 measures positive azimuth to the left. Camera yaw increases to the right.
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
        # Sample left, central and right starting offsets for test coverage.
        offsets = (-random.uniform(51, 76), random.uniform(-17, 17), random.uniform(51, 76))
        if recording.split != "test":
            offsets = (random.choice(offsets),)
        for offset in offsets:
            heading = angle(bearing - float(offset))
            endpoint = points[frame + turn_ticks][0]
            windows.append(SourceWindow(frame / 10, heading, angle(endpoint[2] - heading), endpoint[3]))
    return windows
