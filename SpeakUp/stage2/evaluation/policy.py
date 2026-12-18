import argparse
import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
import torch
from pydantic import TypeAdapter
from safetensors.torch import load_model
from torch import Tensor
from SpeakUp.stage2.configs.policy import InspectionPolicyConfig, ReplayPolicyConfig
from SpeakUp.stage2.data.transition import (
    Replay,
    actor_input,
    load_normalized_transition,
    replay_stream,
)
from SpeakUp.stage2.evaluation.bootstrap import cluster_bootstrap
from SpeakUp.stage2.models.policy import action_probabilities
from SpeakUp.stage2.models.transition import InspectionActor


@torch.inference_mode()
def evaluate_greedy_policy(
    actor: InspectionActor, replays: Iterator[dict[str, Replay]], cost: float
) -> dict[str, object]:
    results = defaultdict(lambda: defaultdict(int))
    for replays_batch in replays:
        for hearing, data in replays_batch.items():
            rows = torch.arange(len(data.opening), device=data.opening.device)
            for mode in ("observations", "averaged", "forecasts"):
                hypotheses = actor_input(data.predicted, mode)
                action = actor.inspect(data.opening, hypotheses, data.commands)[0].argmax(dim=-1)
                answer = actor.confirm(data.opening, data.observed[rows, action], action)[0] >= 0
                visible = data.visible[rows, action]
                moved = action != 1
                reward = answer.float() * (2 * visible.float() - 1) - cost * moved
                score = results[f"{hearing}_{mode}"]
                score["cases"] += len(rows)
                score["success"] += int((answer & visible).sum())
                score["wrong_confirmation"] += int((answer & ~visible).sum())
                score["reveals"] += int((answer & visible & ~data.visible[:, 1]).sum())
                score["moves"] += int(moved.sum())
                score["mean_reward"] += float(reward.sum())
    for score in results.values():
        score["mean_reward"] /= score["cases"]
    return dict(results)


@torch.inference_mode()
def evaluate_policy(
    actor: InspectionActor,
    replays: Iterator[dict[str, Replay]],
    policy: ReplayPolicyConfig,
    cost: float,
    seed: int,
    draws: int,
) -> dict[str, object]:
    results: dict[str, dict[str, dict[str, int | float]]] = {}
    returns: dict[str, dict[str, Tensor]] = {}
    rooms = []
    scores = defaultdict(list)
    for replay in replays:
        rooms.append(replay["stereo"].rooms.cpu())
        for hearing, data in replay.items():
            confirm = actor.confirm_all(data.opening, data.observed) >= 0
            moves = data.commands != 0
            correct = confirm & data.visible
            incorrect = confirm & ~data.visible
            reward = correct.float() - incorrect.float() - cost * moves
            for mode in ("observations", "averaged", "forecasts"):
                logits = actor.inspect(data.opening, actor_input(data.predicted, mode), data.commands)[0]
                condition = f"{hearing}_{mode}"
                for method in ("greedy", "softmax", "epsilon_greedy"):
                    probability = action_probabilities(logits, method, policy.epsilon, policy.temperature)
                    scores[condition, method].append(
                        torch.stack(
                            [(probability * metric).sum(dim=1) for metric in (correct, incorrect, moves, reward)], dim=1
                        ).cpu()
                    )
    for (condition, method), batches in scores.items():
        values = torch.cat(batches)
        returns.setdefault(condition, {})[method] = values[:, 3]
        success, wrong, movement, reward_mean = values.mean(dim=0).tolist()
        results.setdefault(condition, {})[method] = {
            "cases": len(values),
            "success_rate": success,
            "wrong_confirmation_rate": wrong,
            "movement_rate": movement,
            "mean_reward": reward_mean,
        }
    room_interval = cluster_bootstrap(torch.cat(rooms).numpy(), seed, draws)[0]
    contrasts = {}
    for name, reference in (
        ("forecast_vs_observation", "stereo_observations"),
        ("forecast_vs_averaged", "stereo_averaged"),
        ("stereo_vs_muted_with_forecasts", "muted_forecasts"),
    ):
        comparisons = {}
        for method, rewards in returns["stereo_forecasts"].items():
            gain = rewards - returns[reference][method]
            comparisons[method] = {
                "mean_reward_gain": float(gain.mean()),
                "paired_room_interval": room_interval(gain.cpu().numpy()),
            }
        contrasts[name] = comparisons
    return {"scores": results, "comparisons": contrasts}


def evaluate_fixed_policy(fit: Path, policy_fit: Path) -> None:
    policy = TypeAdapter(InspectionPolicyConfig).validate_json(
        (policy_fit / "policy-config.json").read_text(), extra="ignore"
    )
    settings, predictor, normalizer, audio_history = load_normalized_transition(fit)
    heldout = replay_stream(("panorama-test",), predictor, normalizer, settings, policy, audio_history)
    actor = InspectionActor(normalizer.policy_width, policy.hidden).cuda().eval()
    load_model(actor, policy_fit / "inspection-policy.safetensors")
    results = evaluate_greedy_policy(actor, heldout, settings.evaluation.move_cost)
    report = json.dumps(results, indent=2) + "\n"
    (fit / "fixed-policy-results.json").write_text(report)
    print(report, flush=True)


def command_line() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen inspection policies on panorama replays.")
    commands = parser.add_subparsers(dest="command", required=True)
    inspection = commands.add_parser("inspection", help="Score a frozen inspection policy on factual replays.")
    inspection.add_argument("fit", type=Path)
    inspection.add_argument("policy_fit", type=Path)
    args = parser.parse_args()
    evaluate_fixed_policy(args.fit, args.policy_fit)


if __name__ == "__main__":
    command_line()
