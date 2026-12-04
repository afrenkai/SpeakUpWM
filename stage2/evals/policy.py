import argparse
import json
from collections import defaultdict
from pathlib import Path
import torch
from einops import rearrange, repeat
from pydantic import TypeAdapter
from safetensors.torch import load_file, load_model
from torch import Tensor
from torch.utils.data import DataLoader
from stage2.configs.policy import GameButton, GameplayPriorConfig, InspectionPolicyConfig, ReplayPolicyConfig
from stage2.data.transition import (
    Replay,
    TransitionBatch,
    TransitionDataset,
    TransitionNormalization,
    actor_input,
    collect_replays,
    load_normalized_transition,
)
from stage2.evals.bootstrap import cluster_bootstrap
from stage2.models.policy import GameplayPlanner, GameplayPrior, action_probabilities
from stage2.models.transition import InspectionActor


@torch.inference_mode()
def evaluate_greedy_policy(actor: InspectionActor, replays: dict[str, Replay], cost: float) -> dict[str, object]:
    results = {}
    for hearing, data in replays.items():
        rows = torch.arange(len(data.opening), device=data.opening.device)
        for mode in ("observations", "averaged", "forecasts"):
            hypotheses = actor_input(data.predicted, mode)
            action = actor.inspect(data.opening, hypotheses, data.commands)[0].argmax(dim=-1)
            answer = actor.confirm(data.opening, data.observed[rows, action], action)[0] >= 0
            visible = data.visible[rows, action]
            moved = action != 1
            reward = answer.float() * (2 * visible.float() - 1) - cost * moved
            results[f"{hearing}_{mode}"] = {
                "cases": len(rows),
                "success": int((answer & visible).sum()),
                "wrong_confirmation": int((answer & ~visible).sum()),
                "reveals": int((answer & visible & ~data.visible[:, 1]).sum()),
                "moves": int(moved.sum()),
                "mean_reward": float(reward.mean()),
            }
    return results


@torch.inference_mode()
def evaluate_policy(
    actor: InspectionActor, replay: dict[str, Replay], policy: ReplayPolicyConfig, cost: float, seed: int, draws: int
) -> dict[str, object]:
    results: dict[str, dict[str, dict[str, int | float]]] = {}
    returns: dict[str, dict[str, Tensor]] = {}
    for hearing, data in replay.items():
        confirm = actor.confirm_all(data.opening, data.observed) >= 0
        moves = data.commands != 0
        correct = confirm & data.visible
        incorrect = confirm & ~data.visible
        reward = correct.float() - incorrect.float() - cost * moves
        for mode in ("observations", "averaged", "forecasts"):
            logits = actor.inspect(data.opening, actor_input(data.predicted, mode), data.commands)[0]
            condition = f"{hearing}_{mode}"
            results[condition], returns[condition] = {}, {}
            for method in ("greedy", "softmax", "epsilon_greedy"):
                probability = action_probabilities(logits, method, policy.epsilon, policy.temperature)
                realized = (probability * reward).sum(dim=1)
                returns[condition][method] = realized
                results[condition][method] = {
                    "cases": len(logits),
                    "success_rate": float((probability * correct).sum(dim=1).mean()),
                    "wrong_confirmation_rate": float((probability * incorrect).sum(dim=1).mean()),
                    "movement_rate": float((probability * moves).sum(dim=1).mean()),
                    "mean_reward": float(realized.mean()),
                }
    room_interval = cluster_bootstrap(replay["stereo"].rooms.cpu().numpy(), seed, draws)[0]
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


def evaluate_fixed_policy(fit: Path, cache: Path, policy_fit: Path) -> None:
    policy = TypeAdapter(InspectionPolicyConfig).validate_json((policy_fit / "policy-config.json").read_text())
    settings, predictor, normalizer, audio_history = load_normalized_transition(fit)
    heldout = collect_replays([cache / "panorama-test"], predictor, normalizer, settings, policy, audio_history)
    actor = InspectionActor(heldout["stereo"].opening.shape[-1], policy.hidden).cuda().eval()
    load_model(actor, policy_fit / "inspection-policy.safetensors")
    results = evaluate_greedy_policy(actor, heldout, settings.evaluation.move_cost)
    report = json.dumps(results, indent=2) + "\n"
    (fit / "fixed-policy-results.json").write_text(report)
    print(report, flush=True)


def prior_scores(planner: GameplayPlanner, history: TransitionBatch, candidates: Tensor) -> Tensor:
    count = candidates.shape[1]
    steps = planner.history_steps
    video, audio, controls = (
        repeat(value, "b ... -> (b c) ...", c=count)
        for value in (history.video[:, -1:], history.audio[:, -steps:], history.controls[:, -steps:])
    )
    actions = rearrange(candidates, "b c t a -> (b c) t a")
    scores = planner.prior.log_likelihood(video, audio, controls, actions).mean(dim=1)
    return rearrange(scores, "(b c) -> b c", c=count)


def append_ranks(results: dict[str, list[Tensor]], name: str, errors: Tensor) -> None:
    recorded = errors[:, :1]
    tied = torch.isclose(errors, recorded, atol=1e-6, rtol=0).sum(dim=1)
    better = (errors < recorded - 1e-6).sum(dim=1)
    results[f"{name}_top1"].append(((better == 0).float() / tied).cpu())
    results[f"{name}_rank"].append((better + (tied + 1) / 2).cpu())


@torch.inference_mode()
def score_gameplay(
    planner: GameplayPlanner,
    normalizer: TransitionNormalization,
    data: TransitionDataset,
    policy: GameplayPriorConfig,
    seed: int,
    workers: int,
    draws: int,
) -> dict[str, object]:
    device = next(planner.prior.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    history_steps = planner.predictor.context
    movement_columns = 5 + tuple(GameButton).index(GameButton.JUMP)
    loader = DataLoader(data, batch_size=4, num_workers=workers, pin_memory=True)
    results: dict[str, list[Tensor]] = defaultdict(list)
    matches: list[int] = []
    for row in loader:
        matches.extend(row["group"].tolist())
        batch = normalizer.normalize_groups(row)
        video, audio, controls = batch.video, batch.audio, batch.controls
        history = TransitionBatch(video[:, :history_steps], audio[:, :history_steps], controls[:, :history_steps])
        muted = TransitionBatch(history.video, torch.zeros_like(history.audio), history.controls)
        target = controls[:, history_steps:]
        goal = video[:, -1]
        proposals = planner.propose(history, target.shape[1], policy.proposals, generator)
        candidates = torch.cat((target[:, None], proposals), dim=1)
        prior_stereo = -prior_scores(planner, history, candidates)
        prior_muted = -prior_scores(planner, muted, candidates)
        results["prior_stereo_nll"].append(prior_stereo[:, 0].cpu())
        results["prior_muted_nll"].append(prior_muted[:, 0].cpu())
        append_ranks(results, "prior_stereo", prior_stereo)
        append_ranks(results, "prior_muted", prior_muted)
        stereo_errors = planner.goal_errors(history, goal, candidates)
        muted_errors = planner.goal_errors(muted, goal, candidates)
        geometry_errors = planner.goal_errors(history, goal, candidates, geometry_only=True)
        for name, errors in (("stereo", stereo_errors), ("muted", muted_errors), ("geometry", geometry_errors)):
            append_ranks(results, name, errors)
            results[f"{name}_factual_goal_mae"].append(errors[:, 0].cpu())
            results[f"{name}_best_proposal_goal_mae"].append(errors[:, 1:].min(dim=1).values.cpu())
        # Share the factual camera motion across the alternatives to expose movement and button discrimination.
        for name, axes in (("fixed_camera", slice(1, 3)), ("fixed_motion", slice(movement_columns))):
            fixed = candidates.clone()
            fixed[..., axes] = target[:, None, :, axes]
            append_ranks(results, f"{name}_stereo", planner.goal_errors(history, goal, fixed))
            append_ranks(results, f"{name}_muted", planner.goal_errors(muted, goal, fixed))
        results["factual_buttons"].append(target[..., 5:].mean(dim=1).cpu())
        results["proposed_buttons"].append(proposals[..., 5:].mean(dim=(1, 2)).cpu())
    scores = {name: torch.cat(values) for name, values in results.items()}
    reduced = {name: values.mean(dim=0).tolist() for name, values in scores.items()}
    match_interval, match_count = cluster_bootstrap(matches, seed, draws)
    comparisons = {}
    for name, score, reference in (
        ("stereo_vs_muted", "stereo_top1", "muted_top1"),
        ("stereo_vs_geometry", "stereo_top1", "geometry_top1"),
        ("fixed_camera_stereo_vs_muted", "fixed_camera_stereo_top1", "fixed_camera_muted_top1"),
    ):
        gain = scores[score] - scores[reference]
        comparisons[name] = {
            "gain": float(gain.mean()),
            "paired_match_interval": match_interval(gain.numpy()),
        }
    return {
        "windows": len(data),
        "matches": match_count,
        "candidates": policy.proposals + 1,
        "chance_top1": 1 / (policy.proposals + 1),
        "metrics": {
            name: value for name, value in reduced.items() if name not in ("factual_buttons", "proposed_buttons")
        },
        "comparisons": comparisons,
        "button_duty_cycles": {
            button.name.lower(): {
                "factual": reduced["factual_buttons"][index],
                "proposed": reduced["proposed_buttons"][index],
            }
            for index, button in enumerate(GameButton)
        },
    }


def evaluate_gameplay_policy(fit: Path, sources: list[Path], output: Path) -> None:
    settings, predictor, normalizer, history_steps = load_normalized_transition(fit)
    policy = GameplayPriorConfig.model_validate_json((fit / "action-prior.json").read_text())
    scales = settings.fit.recorded_controls.axis_scales
    prior = GameplayPrior(policy, normalizer.video_width, normalizer.audio_width, scales[:2]).cuda().eval()
    prior.load_state_dict(load_file(fit / "action-prior.safetensors"))
    planner = GameplayPlanner(prior, predictor, history_steps)
    report = {}
    for path in sources:
        data = TransitionDataset(path, True, len(scales), 1, labels=("group",))
        result = score_gameplay(
            planner,
            normalizer,
            data,
            policy,
            settings.fit.seed,
            settings.transition.workers,
            settings.evaluation.bootstrap_draws,
        )
        report[path.name] = result
        print(f"Scored {result['windows']} of {path.name} across {result['matches']} matches.", flush=True)
    output.write_text(json.dumps(report, indent=2) + "\n")


def command_line() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("inspection", help="Score a frozen inspection policy on factual replays.")
    command.add_argument("fit", type=Path)
    command.add_argument("cache", type=Path)
    command.add_argument("policy_fit", type=Path)

    command = commands.add_parser("gameplay", help="Score the gameplay policy against recorded actions.")
    command.add_argument("fit", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("sources", type=Path, nargs="+")

    args = parser.parse_args()
    if args.command == "inspection":
        evaluate_fixed_policy(args.fit, args.cache, args.policy_fit)
    elif args.command == "gameplay":
        evaluate_gameplay_policy(args.fit, args.sources, args.output)


if __name__ == "__main__":
    command_line()
