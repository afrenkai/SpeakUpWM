from __future__ import annotations
import argparse
from collections.abc import Iterator
from contextlib import closing
from itertools import islice, repeat
from multiprocessing.connection import Connection
from pathlib import Path
import habitat_sim
import numpy as np
from habitat_sim import Simulator
from habitat_sim.errors import GreedyFollowerError
from habitat_sim.utils.common import quat_from_coeffs, quat_rotate_vector
from numpy.typing import NDArray
from PIL import Image
from scipy.signal import resample_poly
from stage2.data.omniecho_nav import (
    directional_stereo,
    load_episodes,
    load_foa,
    nearest_recording,
    policy_episodes,
    select_test_episodes,
    write_navigation_archive,
)
from stage2.data.omniecho_nav_types import (
    NavAction,
    NavigationEpisode,
    NavigationScore,
    ObservedAction,
    PolicyAction,
    ReplayStep,
)


def open_scene(scene: Path, renderer: bool = True, render_device: int = 0) -> habitat_sim.Simulator:
    settings = habitat_sim.SimulatorConfiguration()
    settings.scene_id = str(scene.with_suffix(".stage_config.json"))
    settings.enable_physics = False
    settings.create_renderer = renderer
    settings.gpu_device_id = render_device
    camera = habitat_sim.CameraSensorSpec()
    camera.uuid = "rgb"
    camera.sensor_type = habitat_sim.SensorType.COLOR
    camera.resolution = [480, 640]
    camera.position = [0.0, 0.45, 0.0]
    camera.hfov = 79.0
    agent = habitat_sim.agent.AgentConfiguration()
    agent.sensor_specifications = [camera] if renderer else []
    agent.action_space = {
        "forward": habitat_sim.ActionSpec("move_forward", habitat_sim.ActuationSpec(amount=0.25)),
        "left": habitat_sim.ActionSpec("turn_left", habitat_sim.ActuationSpec(amount=15.0)),
        "right": habitat_sim.ActionSpec("turn_right", habitat_sim.ActuationSpec(amount=15.0)),
    }
    simulator = habitat_sim.Simulator(habitat_sim.Configuration(settings, [agent]))
    if not simulator.pathfinder.load_nav_mesh(str(scene.with_suffix(".navmesh"))):
        simulator.close()
        raise RuntimeError(f"Could not load the navigation mesh for {scene.stem}.")
    return simulator


def reset_episode(simulator: habitat_sim.Simulator, episode: NavigationEpisode) -> None:
    state = habitat_sim.AgentState()
    state.position = np.asarray(episode.start, dtype=np.float32)
    state.rotation = quat_from_coeffs(np.asarray(episode.rotation))
    simulator.get_agent(0).set_state(state)


def distance_to_goal(simulator: habitat_sim.Simulator, episode: NavigationEpisode) -> float:
    path = habitat_sim.ShortestPath()
    path.requested_start = simulator.get_agent(0).get_state().position
    path.requested_end = episode.goal
    if not simulator.pathfinder.find_path(path):
        return float("inf")
    return float(path.geodesic_distance)


def observe_audio(
    simulator: habitat_sim.Simulator, episode: NavigationEpisode, seconds: float
) -> tuple[int, NDArray[np.float32], str, float]:
    state = simulator.get_agent(0).get_state()
    recording, offset = nearest_recording(episode, tuple(state.position))
    rate, foa = load_foa(recording.path, seconds)
    forward = quat_rotate_vector(state.rotation, np.array([0.0, 0.0, -1.0]))[[0, 2]]
    left = quat_rotate_vector(state.rotation, np.array([-1.0, 0.0, 0.0]))[[0, 2]]
    stereo = directional_stereo(foa, episode.real_from_world, forward, left)
    return rate, stereo, recording.path.stem, offset


def observe_rgb(simulator: habitat_sim.Simulator) -> NDArray[np.uint8]:
    return np.asarray(simulator.get_sensor_observations()["rgb"][..., :3]).copy()


def execute_action(simulator: habitat_sim.Simulator, action: NavAction) -> None:
    # Get observations separately so a candidate can execute more than one action between frames.
    if action != "stop":
        simulator.get_agent(0).act(action)


def policy_frame(simulator: habitat_sim.Simulator, size: int) -> NDArray[np.uint8]:
    return resize_policy_frame(observe_rgb(simulator), size)


def resize_policy_frame(frame: NDArray[np.uint8], size: int) -> NDArray[np.uint8]:
    return np.asarray(Image.fromarray(frame).resize((size, size), Image.Resampling.BILINEAR))


def policy_audio(simulator: habitat_sim.Simulator, episode: NavigationEpisode, sample_rate: int) -> NDArray[np.float16]:
    rate, wave, recording, distance = observe_audio(simulator, episode, 1.0)
    if not wave.size:
        raise ValueError(f"Recording {recording} at {distance:.2f} m has no samples.")
    audio = resample_poly(wave, sample_rate, rate, axis=0)[:sample_rate]
    return np.pad(audio, ((0, sample_rate - len(audio)), (0, 0))).astype(np.float16)


def expert_actions(simulator: habitat_sim.Simulator, episode: NavigationEpisode, radius: float) -> list[NavAction]:
    follower = simulator.make_greedy_follower(goal_radius=radius)
    path = follower.find_path(np.asarray(episode.goal, dtype=np.float32))
    return ["stop" if action is None else action for action in path]


def expert_goal(
    simulator: habitat_sim.Simulator, episode: NavigationEpisode, size: int
) -> tuple[NDArray[np.uint8], list[NavAction]]:
    reset_episode(simulator, episode)
    path = expert_actions(simulator, episode, episode.goal_radius)
    for action in path:
        execute_action(simulator, action)
    image = policy_frame(simulator, size)
    reset_episode(simulator, episode)
    return image, path


def expert_variants(
    simulator: Simulator, episode: NavigationEpisode, path: list[NavAction], seed: int | None
) -> Iterator[list[NavAction] | None]:
    yield path
    if seed is None:
        return
    reset_episode(simulator, episode)
    random = np.random.default_rng(np.random.SeedSequence([seed, episode.episode_id]))
    turn = int(random.choice([-3, -2, 2, 3]))
    action = "left" if turn < 0 else "right"
    for adjustment in range(abs(turn)):
        execute_action(simulator, action)
    try:
        yield expert_actions(simulator, episode, episode.goal_radius)
    except GreedyFollowerError:
        yield None


def write_scene_cache(
    scene: Path,
    episodes: list[NavigationEpisode],
    destination: Path,
    size: int,
    audio_rate: int,
    steps: int,
    seed: int | None,
) -> tuple[int, int, int]:
    frames, audio, goals, labels, lengths = [], [], [], [], []
    skipped = 0
    action_ids = {action.value: index for index, action in enumerate(PolicyAction)}
    with closing(open_scene(scene)) as simulator:
        for episode in episodes:
            try:
                goal, path = expert_goal(simulator, episode, size)
            except GreedyFollowerError:
                skipped += 1
                continue
            for trace in expert_variants(simulator, episode, path, seed):
                if trace is None or len(trace) > steps:
                    skipped += 1
                    continue
                goals.append(goal)
                lengths.append(len(trace))
                for action in trace:
                    frames.append(policy_frame(simulator, size))
                    audio.append(policy_audio(simulator, episode, audio_rate))
                    labels.append(action_ids[action])
                    execute_action(simulator, action)
    if not frames:
        raise ValueError(f"No reachable expert trajectories in {scene.stem}.")
    write_navigation_archive(
        destination,
        rgb=np.stack(frames),
        audio=np.stack(audio),
        goals=np.stack(goals),
        targets=labels,
        lengths=lengths,
        skipped=skipped,
        audio_rate=audio_rate,
    )
    return len(lengths), len(labels), skipped


def render_training(
    root: Path,
    output: Path,
    seed: int,
    size: int,
    audio_rate: int,
    steps: int,
    shard: int,
    shards: int,
) -> None:
    splits = policy_episodes(load_episodes(root), seed)
    groups = [
        (split, scene, episodes) for split in ("train", "validation") for scene, episodes in splits[split].items()
    ]
    for split, scene, episodes in groups[shard::shards]:
        destination = output / split / f"{scene.stem}.npz"
        if destination.exists():
            continue
        trajectories, actions, skipped = write_scene_cache(
            scene, episodes, destination, size, audio_rate, steps, seed if split == "train" else None
        )
        print(
            f"{split}/{scene.stem}: {trajectories} expert trajectories, {actions} actions, {skipped} skipped",
            flush=True,
        )


def score_navigation(
    initial: float, remaining: float, traveled: float, stopped: bool, radius: float
) -> NavigationScore:
    if not np.isfinite(initial):
        raise ValueError("The episode starts outside the goal's navigation island.")
    success = stopped and remaining < radius
    return {
        "success": success,
        "spl": float(success) * initial / max(initial, traveled) if initial > 0 else float(success),
        "final_distance_m": remaining,
        "path_length_m": traveled,
    }


def learned_actions(
    simulator: habitat_sim.Simulator,
    episode: NavigationEpisode,
    connection: Connection,
    size: int,
    audio_rate: int | None,
) -> Iterator[ObservedAction]:
    goal = expert_goal(simulator, episode, size)[0]
    connection.send(("reset", goal))
    commands = tuple(PolicyAction)
    while True:
        sound = None if audio_rate is None else policy_audio(simulator, episode, audio_rate)
        frame = observe_rgb(simulator)
        connection.send(("observation", (resize_policy_frame(frame, size), sound)))
        yield commands[connection.recv()], frame, sound


def rollout_actions(
    simulator: habitat_sim.Simulator,
    episode: NavigationEpisode,
    connection: Connection | None,
    arm: str,
    size: int,
    audio_rate: int,
) -> Iterator[ObservedAction]:
    if arm == "expert":
        path = expert_actions(simulator, episode, episode.goal_radius)
        return ((PolicyAction(action), None, None) for action in path)
    if arm == "straight_oracle_stop":
        return repeat((PolicyAction.FORWARD, None, None))
    assert connection is not None
    rate = audio_rate if arm == "speakup_stereo" else None
    return learned_actions(simulator, episode, connection, size, rate)


def replay_step(
    simulator: habitat_sim.Simulator, frame: NDArray[np.uint8] | None, distance: float, action: str
) -> ReplayStep:
    pixels = observe_rgb(simulator) if frame is None else frame
    position = np.asarray(simulator.get_agent(0).get_state().position).copy()
    return ReplayStep(pixels, position, distance, action)


def write_replay(
    destination: Path,
    trace: list[ReplayStep],
    episode: NavigationEpisode,
    audio_rate: int,
    opening: NDArray[np.float16] | None,
) -> None:
    write_navigation_archive(
        destination,
        compress=True,
        rgb=np.stack([step.rgb for step in trace]),
        position=np.stack([step.position for step in trace]),
        distance_m=[step.distance_m for step in trace],
        action=[step.action for step in trace],
        goal=episode.goal,
        radius=episode.goal_radius,
        sample_rate=audio_rate,
        opening_audio=opening if opening is not None else np.empty((0, 2), dtype=np.float16),
    )


def rollout(
    simulator: habitat_sim.Simulator,
    episode: NavigationEpisode,
    connection: Connection | None,
    arm: str,
    steps: int,
    size: int,
    audio_rate: int,
    recording: Path | None = None,
) -> NavigationScore:
    reset_episode(simulator, episode)
    initial = distance_to_goal(simulator, episode)
    actions = rollout_actions(simulator, episode, connection, arm, size, audio_rate)
    oracle_stop = arm == "straight_oracle_stop"
    agent = simulator.get_agent(0)
    stopped = False
    distance = 0.0
    trace: list[ReplayStep] = []
    opening = None
    for action, frame, sound in islice(actions, steps):
        if recording is not None:
            if not trace:
                opening = sound
            trace.append(replay_step(simulator, frame, distance_to_goal(simulator, episode), action.value))
        if action == PolicyAction.STOP:
            stopped = True
            break
        before = agent.get_state().position.copy()
        execute_action(simulator, action.value)
        distance += float(np.linalg.norm(agent.get_state().position - before))
        if oracle_stop and distance_to_goal(simulator, episode) < episode.goal_radius:
            stopped = True
            break
    remaining = distance_to_goal(simulator, episode)
    if recording is not None:
        if not stopped:
            trace.append(replay_step(simulator, None, remaining, "limit"))
        write_replay(recording, trace, episode, audio_rate, opening)
    return score_navigation(initial, remaining, distance, stopped, episode.goal_radius)


def run_policy_worker(
    root: Path,
    connection_fd: int,
    arm: str,
    seed: int,
    steps: int,
    size: int,
    rate: int,
    episode_ids: tuple[int, ...] = (),
    recordings: Path | None = None,
    render_device: int = 0,
) -> None:
    with Connection(connection_fd) as connection:
        scenes = select_test_episodes(load_episodes(root), seed, episode_ids)
        for scene, episodes in scenes.items():
            with closing(open_scene(scene, render_device=render_device)) as simulator:
                for episode in episodes:
                    try:
                        recording = (
                            recordings / f"{scene.stem}-{episode.episode_id}.npz" if recordings is not None else None
                        )
                        values = rollout(simulator, episode, connection, arm, steps, size, rate, recording)
                    except GreedyFollowerError:
                        values = {"success": False, "spl": 0.0, "expert_path_unavailable": True}
                    connection.send(("score", dict(values, scene=scene.stem, episode=episode.episode_id)))
        connection.send(("done", None))


def command_line() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("cache", help="Render expert observations from the training and validation scenes.")
    command.add_argument("root", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("--seed", type=int, default=67)
    command.add_argument("--size", type=int, default=224)
    command.add_argument("--audio-rate", type=int, default=16000)
    command.add_argument("--steps", type=int, default=96)
    command.add_argument("--shard", type=int, default=0)
    command.add_argument("--shards", type=int, default=1)

    command = commands.add_parser("worker", help="Apply a navigation policy in the held-out scenes.")
    command.add_argument("root", type=Path)
    command.add_argument("connection_fd", type=int)
    command.add_argument("arm")
    command.add_argument("seed", type=int)
    command.add_argument("steps", type=int)
    command.add_argument("size", type=int)
    command.add_argument("rate", type=int)
    command.add_argument("--episode", action="append", type=int, default=[])
    command.add_argument("--record", type=Path)
    command.add_argument("--render-device", type=int, default=0)

    args = parser.parse_args()
    if args.command == "cache":
        render_training(
            args.root,
            args.output,
            args.seed,
            args.size,
            args.audio_rate,
            args.steps,
            args.shard,
            args.shards,
        )
    elif args.command == "worker":
        run_policy_worker(
            args.root,
            args.connection_fd,
            args.arm,
            args.seed,
            args.steps,
            args.size,
            args.rate,
            tuple(args.episode),
            args.record,
            args.render_device,
        )


if __name__ == "__main__":
    command_line()
