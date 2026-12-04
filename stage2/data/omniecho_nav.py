from __future__ import annotations
import gzip
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.io import wavfile
from stage2.data.omniecho_nav_types import NavigationEpisode, Position, Recording


def recording_path(root: Path, upstream_path: str) -> Path:
    marker = "audio/case3/"
    if marker not in upstream_path:
        raise ValueError("The recording path must refer to the published audio/case3 directory.")
    path = upstream_path.rsplit(marker, 1)[1]
    relative = PurePosixPath(path)
    if not path or relative.is_absolute() or ".." in relative.parts:
        raise ValueError("The recording path must refer to the published audio/case3 directory.")
    return root / marker / relative


def load_episodes(root: Path, split: str = "case3_vln") -> list[NavigationEpisode]:
    scenes = root / "scene_data/case3_ce"
    directory = scenes / "episodes"
    with gzip.open(directory / f"{split}.json.gz", "rt") as stream:
        episodes = json.load(stream)["episodes"]
    with (directory / f"{split}_audio_sidecar.jsonl").open() as stream:
        metadata = (json.loads(line) for line in stream)
        sidecars = {(row["scene_id"], int(row["episode_id"])): row for row in metadata}
    results = []
    for episode in episodes:
        scene = Path(episode["scene_id"])
        episode_id = int(episode["episode_id"])
        sidecar = sidecars[(scene.stem, episode_id)]
        (goal,) = episode["goals"]
        results.append(
            NavigationEpisode(
                episode_id,
                scenes / scene,
                tuple(episode["start_position"]),
                tuple(episode["start_rotation"]),
                tuple(goal["position"]),
                float(goal["radius"]),
                sidecar["task_instruction"],
                np.asarray(sidecar["coordinate_system"]["forward"]["A"], dtype=np.float64),
                tuple(
                    Recording(tuple(row["glb"]), recording_path(root, row["audio_path"]))
                    for row in sidecar["recordings"]
                ),
            )
        )
    return results


def policy_episodes(episodes: list[NavigationEpisode], seed: int) -> dict[str, dict[Path, list[NavigationEpisode]]]:
    by_scene: dict[Path, list[NavigationEpisode]] = defaultdict(list)
    for episode in episodes:
        by_scene[episode.scene].append(episode)
    scenes = sorted(by_scene)
    if len(scenes) < 5:
        raise ValueError("The navigation policy needs at least five distinct scenes.")
    order = np.random.default_rng(seed).permutation(len(scenes))
    holdout_count = len(order) // 5
    split_indices = {
        "train": order[2 * holdout_count :],
        "validation": order[:holdout_count],
        "test": order[holdout_count : 2 * holdout_count],
    }
    return {
        split: {scenes[index]: by_scene[scenes[index]] for index in indices} for split, indices in split_indices.items()
    }


def select_test_episodes(
    episodes: list[NavigationEpisode], seed: int, episode_ids: tuple[int, ...]
) -> dict[Path, list[NavigationEpisode]]:
    scenes = policy_episodes(episodes, seed)["test"]
    wanted = set(episode_ids)
    if not wanted:
        return scenes
    selected = {}
    for scene, entries in scenes.items():
        matches = [episode for episode in entries if episode.episode_id in wanted]
        if matches:
            selected[scene] = matches
    if {episode.episode_id for entries in selected.values() for episode in entries} != wanted:
        raise ValueError("Each requested episode must belong to the test split.")
    return selected


def write_navigation_archive(destination: Path, *, compress: bool = False, **arrays: ArrayLike) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    write = np.savez_compressed if compress else np.savez
    with TemporaryDirectory(dir=destination.parent) as scratch:
        temporary = Path(scratch) / "observations.npz"
        write(temporary, **arrays)
        temporary.replace(destination)


def nearest_recording(episode: NavigationEpisode, position: Position) -> tuple[Recording, float]:
    offsets = np.asarray([recording.position for recording in episode.recordings]) - position
    distances = np.hypot(offsets[:, 0], offsets[:, 2])
    nearest = int(distances.argmin())
    return episode.recordings[nearest], float(distances[nearest])


@lru_cache(maxsize=128)
def load_foa(path: Path, seconds: float) -> tuple[int, NDArray[np.float32]]:
    rate, samples = wavfile.read(path)
    if samples.ndim != 2 or samples.shape[1] != 4:
        raise ValueError("Expected four first-order ambisonic channels in ACN order.")
    clip = samples[: round(rate * seconds)].astype(np.float32)
    if np.issubdtype(samples.dtype, np.integer):
        clip /= float(np.iinfo(samples.dtype).max)
    return rate, clip


def directional_stereo(
    foa: NDArray[np.float32],
    real_from_world: NDArray[np.float64],
    forward: NDArray[np.float64],
    left: NDArray[np.float64],
) -> NDArray[np.float32]:
    # The published alignment can mirror the room. Invert it before projecting onto the listener axes.
    real_to_ears = np.stack((forward, left)) @ np.linalg.inv(real_from_world)
    ego_forward, ego_left = real_to_ears @ foa[:, [3, 1]].T
    sum_signal = foa[:, 0] + ego_forward / np.sqrt(2)
    difference = ego_left / np.sqrt(2)
    return (np.stack((sum_signal + difference, sum_signal - difference), axis=-1) / 2).astype(np.float32)
