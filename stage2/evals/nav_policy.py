import argparse
import json
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from stage2.configs.policy import NavigationTrainingReport
from stage2.data.nav_policy_features import PolicyEncoders
from stage2.data.omniecho_nav_types import NavigationTrial
from stage2.models.policy import NavigationPolicy


@contextmanager
def simulator_connection(command: list[str], method: str, arguments: list[str]) -> Iterator[Connection]:
    connection, worker = Pipe()
    with connection, worker:
        worker_fd = worker.fileno()
        options = [*command, str(worker_fd), method, *arguments]
        with subprocess.Popen(options, pass_fds=(worker_fd,)) as environment:
            # The parent must close this endpoint to receive EOF if Habitat exits early.
            worker.close()
            try:
                yield connection
            except EOFError as error:
                raise RuntimeError(
                    "The navigation simulator closed the connection before it sent all scores."
                ) from error
            finally:
                connection.close()
        if environment.returncode:
            raise RuntimeError(f"The navigation simulator exited with status {environment.returncode}.")


def receive_trials(
    connection: Connection,
    model: NavigationPolicy,
    encoder: PolicyEncoders,
    training: NavigationTrainingReport,
    method: str,
) -> list[NavigationTrial]:
    scores: list[NavigationTrial] = []
    while True:
        operation, payload = connection.recv()
        match operation:
            case "reset":
                goal = encoder.vision(torch.from_numpy(payload)[None], training.backbone)
                hidden = None
                previous = torch.full((1, 1), model.actions, device=goal.device, dtype=torch.long)
            case "observation":
                image, waveform = payload
                visual = encoder.vision(torch.from_numpy(image)[None], training.backbone)
                sound = (
                    visual.new_zeros((1, training.input_dimensions[1]))
                    if waveform is None
                    else encoder.sound(torch.from_numpy(waveform)[None])
                )
                logits, hidden = model(visual[:, None], sound[:, None], goal, previous, hidden)
                previous = logits.argmax(dim=-1)
                connection.send(int(previous.item()))
            case "score":
                scores.append(payload)
                if len(scores) % 30 == 0:
                    print(f"{method}: evaluated {len(scores)} episodes.", flush=True)
            case "done":
                return scores
            case unexpected:
                raise ValueError(f"Unknown simulator message {unexpected}.")


@torch.inference_mode()
def run(
    root: Path,
    output: Path,
    habitat: Path,
    checkpoint: Path,
    source: Path,
    weights: Path,
    arm: str,
    episode_ids: tuple[int, ...] = (),
    recordings: Path | None = None,
    device_name: str = "cuda",
) -> None:
    training = NavigationTrainingReport.model_validate_json((output / "training.json").read_text())
    config = training.configuration
    device = torch.device(device_name)
    visual_width, audio_width = training.input_dimensions
    model = NavigationPolicy.from_config(config, visual_width, audio_width).to(device).eval()
    model.load_state_dict(load_file(output / "policy.safetensors"))
    encoder = PolicyEncoders(checkpoint, source, weights, device, config.sample_rate)
    results = {}
    methods = (
        (arm, "expert", "straight_oracle_stop")
        if arm == "speakup_stereo" and not episode_ids and recordings is None
        else (arm,)
    )
    command = [
        "uv",
        "run",
        "--no-project",
        "--python",
        str(habitat),
        "-m",
        "stage2.data.omniecho_sim",
        "worker",
        str(root),
    ]
    arguments = [
        str(value) for value in (config.seed, config.episode_steps, config.observation_size, config.sample_rate)
    ]
    for episode_id in episode_ids:
        arguments.extend(("--episode", str(episode_id)))
    if device.type == "cpu":
        arguments.extend(("--render-device", "-1"))
    for method in methods:
        options = arguments if recordings is None else [*arguments, "--record", str(recordings / method)]
        with simulator_connection(command, method, options) as connection:
            scores = receive_trials(connection, model, encoder, training, method)
        results[method] = {
            "episodes": len(scores),
            "scenes": len({row["scene"] for row in scores}),
            "success": float(np.mean([row["success"] for row in scores])),
            "spl": float(np.mean([row["spl"] for row in scores])),
            "trials": scores,
        }
        print(f"{method}: success {results[method]['success']:.3f}, SPL {results[method]['spl']:.3f}.", flush=True)
    destination = output if recordings is None else recordings / arm
    destination.mkdir(parents=True, exist_ok=True)
    temporary = destination / "test.partial"
    temporary.write_text(json.dumps(results, indent=2) + "\n")
    temporary.replace(destination / "test.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark navigation policies on untouched OmniEcho scene splits.")
    for name in ("root", "output", "habitat", "checkpoint", "vjepa_source", "vjepa_weights"):
        parser.add_argument(name, type=Path)
    parser.add_argument("arm", choices=("speakup_stereo", "speakup_video", "vjepa21_b"))
    parser.add_argument("--episode", action="append", type=int, default=[])
    parser.add_argument("--record", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.episode and args.record is None:
        parser.error("Use --record to keep selected-episode scores separate from the full benchmark.")
    run(
        args.root,
        args.output,
        args.habitat,
        args.checkpoint,
        args.vjepa_source,
        args.vjepa_weights,
        args.arm,
        tuple(args.episode),
        args.record,
        args.device,
    )
