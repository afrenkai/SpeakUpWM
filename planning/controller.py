import argparse
from pathlib import Path
import cma
import numpy
import pandas
import torch
import yaml
from beartype import beartype
from einops import reduce, repeat
from jaxtyping import Float, jaxtyped
from torch import Tensor
from torch.utils.data import Dataset, Subset
from data.encoded_windows import is_stream, open_source, source_name
from evals.action_inference import predict
from evals.direction_probe import auc, fit_probe
from evals.eval_types import TurnAudio
from evals.samples import context_audio_variant, kept_steps, resolve_checkpoint, save_summary
from evals.sound_turn import frame_features, interval
from models.joint_encoder import JointEncoder
from planning.planning_types import ControllerConfig, ControllerInputs, Projection
from training.objective import WorldModelObjective, checkpoint_weights, restore_objective
from training.training_types import PretrainConfig


def window_labels(windows: pandas.DataFrame, frames: Path | None) -> pandas.DataFrame:
    if "frame_enemy_in_view" in windows.columns:
        return windows
    assert frames is not None, "cached windows need a frame label file"
    labels = pandas.read_parquet(frames)
    keys = ["media_id", "start", "enemy_slot"]
    merged = windows[keys].merge(labels, on=keys, how="left", validate="one_to_one")
    assert merged.frame_enemy_in_view.notna().all(), "frame labels missing for some windows"
    return merged


def clip_inputs(
    objective: WorldModelObjective,
    dataset: Dataset,
    swapped: Dataset | None,
    index: int,
    variant: TurnAudio,
) -> tuple[Tensor, Tensor, Tensor]:
    device = objective.normalizer.video.mean.device
    clip = {name: tensor.to(device).float() for name, tensor in dataset[index].items()}
    steps = clip["video"].shape[0]
    clip = {
        name: tensor[-kept_steps(name, steps, objective.audio_history_steps) :] if tensor.dim() else tensor
        for name, tensor in clip.items()
    }
    replacement = None if swapped is None else swapped[index]["audio"][-clip["audio"].shape[0] :][None].to(device)
    audio = context_audio_variant(objective, clip["audio"][None], variant, replacement)
    video = objective.normalizer.normalize_video(clip["video"][None])
    audio = objective.prepare_audio(objective.normalizer.normalize_audio(audio))
    return video, audio, clip["actions"]


def recorded_turn(actions: Tensor, context_steps: int, settings: ControllerConfig) -> Tensor:
    return -actions[context_steps:, settings.turn_index].sum() * settings.degrees_per_count


@torch.no_grad()
def controller_inputs(
    objective: WorldModelObjective,
    dataset: Dataset,
    swapped: Dataset | None,
    labels: pandas.DataFrame,
    variant: TurnAudio,
    grid: int,
    settings: ControllerConfig,
) -> ControllerInputs:
    context_steps = objective.context_steps
    audio_end = context_steps + objective.audio_history_steps
    rows: dict[str, list[Tensor]] = {"video": [], "audio": [], "turn": []}
    for index in range(len(dataset)):
        video, audio, actions = clip_inputs(objective, dataset, swapped, index, variant)
        rows["video"].append(frame_features(video[0, context_steps - 1], grid, settings.center_patches).cpu())
        rows["audio"].append(audio[0, audio_end - settings.audio_steps : audio_end].mean(dim=0).cpu())
        rows["turn"].append(recorded_turn(actions, context_steps, settings).cpu())
    return ControllerInputs(
        video=torch.stack(rows["video"]),
        audio=torch.stack(rows["audio"]),
        recorded_turn=torch.stack(rows["turn"]),
        context_yaw_error=torch.tensor(labels.context_yaw_error.to_numpy(), dtype=torch.float32),
    )


def principal_basis(features: Tensor, components: int) -> tuple[Tensor, Tensor]:
    mean = features.mean(dim=0)
    basis = torch.pca_lowrank(features - mean, q=components, center=False)[2]
    return mean, basis


def fit_projection(inputs: ControllerInputs, settings: ControllerConfig) -> Projection:
    video_mean, video_basis = principal_basis(inputs.video, settings.video_components)
    audio_mean, audio_basis = principal_basis(inputs.audio, settings.audio_components)
    projected = torch.cat(((inputs.video - video_mean) @ video_basis, (inputs.audio - audio_mean) @ audio_basis), 1)
    return Projection(video_mean, video_basis, audio_mean, audio_basis, projected.std(dim=0).clamp_min(1e-4))


def project(inputs: ControllerInputs, projection: Projection, settings: ControllerConfig) -> Tensor:
    video = (inputs.video - projection.video_mean) @ projection.video_basis
    audio = (inputs.audio - projection.audio_mean) @ projection.audio_basis
    features = torch.cat((video, audio * float(settings.audio_inputs)), dim=1) / projection.scale
    return torch.cat((features, torch.ones(features.shape[0], 1)), dim=1)


@jaxtyped(typechecker=beartype)
def policy_turn(
    features: Float[Tensor, "clip parameter"], parameters: Float[Tensor, "candidate parameter"], maximum: float
) -> Float[Tensor, "candidate clip"]:
    return maximum * torch.tanh(parameters @ features.T)


def behaviour_clone(features: Tensor, turns: Tensor, settings: ControllerConfig) -> Tensor:
    target = torch.atanh((turns / settings.maximum_turn_degrees).clamp(-0.95, 0.95))
    gram = features.T @ features + settings.clone_ridge * torch.eye(features.shape[1])
    return torch.linalg.solve(gram, features.T @ target)


@jaxtyped(typechecker=beartype)
def turn_controls(
    actions: Float[Tensor, "time control"],
    turns: Float[Tensor, "candidate"],  # noqa: F821
    context_steps: int,
    settings: ControllerConfig,
) -> Float[Tensor, "candidate time control"]:
    candidates = repeat(actions, "time control -> candidate time control", candidate=turns.shape[0]).clone()
    target_steps = actions.shape[0] - context_steps
    per_step = -turns.to(actions) / (target_steps * settings.degrees_per_count)
    candidates[:, context_steps:, settings.turn_index] = repeat(
        per_step, "candidate -> candidate time", time=target_steps
    )
    return candidates


@torch.no_grad()
def fit_reward_probe(
    objective: WorldModelObjective,
    caches: list[tuple[Dataset, pandas.DataFrame]],
    grid: int,
    settings: ControllerConfig,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    generator = torch.Generator().manual_seed(settings.seed)
    features, labels = [], []
    for dataset, table in caches:
        for index in range(len(dataset)):
            video = dataset[index]["video"].float()
            frames = torch.randperm(video.shape[0], generator=generator)[: settings.probe_frames_per_clip]
            normalized = objective.normalizer.normalize_video(video[frames].to(objective.normalizer.video.mean.device))
            features.append(frame_features(normalized, grid, settings.center_patches).cpu())
            labels.append(torch.tensor(table.frame_enemy_in_view.iloc[index], dtype=torch.float32)[frames])
    stacked, targets = torch.cat(features), torch.cat(labels)
    order = torch.randperm(targets.numel(), generator=generator)
    held = order[: targets.numel() // 5]
    kept = order[targets.numel() // 5 :]
    weights, bias = fit_probe(stacked[kept], targets[kept], settings.probe_weight_decay, settings.probe_iterations)
    report = {
        "probe/frames": int(targets.numel()),
        "probe/positive_rate": float(targets.mean()),
        "probe/held_auc": auc(stacked[held] @ weights + bias, targets[held]),
    }
    weights, bias = fit_probe(stacked, targets, settings.probe_weight_decay, settings.probe_iterations)
    return weights, bias, report


@torch.no_grad()
def dream_rewards(
    objective: WorldModelObjective,
    video: Tensor,
    audio: Tensor,
    candidates: Tensor,
    probe: tuple[Tensor, Tensor],
    grid: int,
    settings: ControllerConfig,
    generator: torch.Generator,
    bfloat16: bool,
) -> Tensor:
    device = video.device
    target_steps = candidates.shape[1] - objective.context_steps
    noise_video = torch.randn((settings.n_futures, target_steps, *video.shape[2:]), generator=generator, device=device)
    noise_audio = torch.randn((settings.n_futures, target_steps, audio.shape[-1]), generator=generator, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bfloat16):
        predicted = predict(objective, video, audio, candidates, noise_video, noise_audio, settings.integration_steps)[
            0
        ]
    features = frame_features(predicted.float()[:, settings.reward_start :], grid, settings.center_patches)
    probabilities = torch.sigmoid(features @ probe[0].to(device) + probe[1].to(device))
    return reduce(probabilities, "(candidate future) time -> candidate", "mean", future=settings.n_futures).cpu()


def evolve(
    objective: WorldModelObjective,
    dataset: Dataset,
    features: Tensor,
    initial: Tensor,
    probe: tuple[Tensor, Tensor],
    grid: int,
    settings: ControllerConfig,
    bfloat16: bool,
) -> tuple[Tensor, list[float]]:
    device = objective.normalizer.video.mean.device
    generator = torch.Generator(device=device).manual_seed(settings.seed)
    picker = torch.Generator().manual_seed(settings.seed)
    strategy = cma.CMAEvolutionStrategy(
        initial.tolist(), settings.sigma, {"popsize": settings.population, "seed": settings.seed + 1, "verbose": -9}
    )
    history = []
    for generation in range(settings.generations):
        solutions = torch.from_numpy(numpy.stack(strategy.ask())).float()
        clips = torch.randperm(len(dataset), generator=picker)[: settings.clips_per_generation]
        turns = policy_turn(features[clips], solutions, settings.maximum_turn_degrees)
        rewards = torch.zeros(solutions.shape[0], clips.numel())
        for column, index in enumerate(clips.tolist()):
            video, audio, actions = clip_inputs(objective, dataset, None, index, "true")
            candidates = turn_controls(actions, turns[:, column], objective.context_steps, settings)
            rewards[:, column] = dream_rewards(
                objective, video, audio, candidates, probe, grid, settings, generator, bfloat16
            )
        strategy.tell(solutions.tolist(), (-rewards.mean(dim=1)).tolist())
        history.append(float(rewards.mean()))
        print(f"generation {generation} mean reward {history[-1]:.4f} best {float(rewards.mean(1).max()):.4f}")
    return torch.tensor(strategy.result.xfavorite, dtype=torch.float32), history


def toward_enemy(turns: Tensor, yaw_error: Tensor) -> Tensor:
    return ((turns > 0) == (yaw_error > 0)).float()


@torch.no_grad()
def evaluate_cache(
    objective: WorldModelObjective,
    name: str,
    dataset: Dataset,
    swapped: Dataset | None,
    labels: pandas.DataFrame,
    policies: dict[str, Tensor],
    projection: Projection,
    probe: tuple[Tensor, Tensor],
    grid: int,
    settings: ControllerConfig,
    variants: tuple[TurnAudio, ...],
    bfloat16: bool,
) -> dict[str, object]:
    summary: dict[str, object] = {}
    toward: dict[str, dict[str, Tensor]] = {}
    for variant in variants:
        inputs = controller_inputs(objective, dataset, swapped, labels, variant, grid, settings)
        features = project(inputs, projection, settings)
        yaw = inputs.context_yaw_error
        prefix = f"{name}/{variant}"
        summary[f"{prefix}/recorded/toward"] = float(toward_enemy(inputs.recorded_turn, yaw).mean())
        summary[f"{prefix}/recorded/remaining_yaw"] = float((yaw - inputs.recorded_turn).abs().mean())
        summary[f"{prefix}/no_turn/remaining_yaw"] = float(yaw.abs().mean())
        names = list(policies)
        turns = policy_turn(
            features, torch.stack([policies[policy] for policy in names]), settings.maximum_turn_degrees
        )
        for row, policy_name in enumerate(names):
            chosen = toward_enemy(turns[row], yaw)
            toward.setdefault(policy_name, {})[variant] = chosen
            summary[f"{prefix}/{policy_name}/toward"] = float(chosen.mean())
            summary[f"{prefix}/{policy_name}/toward_ci"] = interval(chosen, settings.bootstrap_draws, settings.seed)
            summary[f"{prefix}/{policy_name}/remaining_yaw"] = float((yaw - turns[row]).abs().mean())
            summary[f"{prefix}/{policy_name}/mean_abs_turn"] = float(turns[row].abs().mean())
            if variant != "true":
                difference = toward[policy_name]["true"] - chosen
                summary[f"{prefix}/{policy_name}/true_minus_toward"] = float(difference.mean())
                summary[f"{prefix}/{policy_name}/true_minus_toward_ci"] = interval(
                    difference, settings.bootstrap_draws, settings.seed
                )
                summary[f"{prefix}/{policy_name}/changed_sign"] = float((difference != 0).float().mean())
        device = objective.normalizer.video.mean.device
        generator = torch.Generator(device=device).manual_seed(settings.seed)
        columns = [*names, "recorded", "mirrored"]
        rewards = torch.zeros(len(columns), min(settings.dream_evaluation_clips, len(dataset)))
        for index in range(rewards.shape[1]):
            video, audio, actions = clip_inputs(objective, dataset, swapped, index, variant)
            candidate_turns = torch.cat(
                (turns[:, index], inputs.recorded_turn[index : index + 1], -inputs.recorded_turn[index : index + 1])
            )
            candidates = turn_controls(actions, candidate_turns, objective.context_steps, settings)
            rewards[:, index] = dream_rewards(
                objective, video, audio, candidates, probe, grid, settings, generator, bfloat16
            )
        for row, policy_name in enumerate(columns):
            summary[f"{prefix}/{policy_name}/dream_reward"] = float(rewards[row].mean())
            summary[f"{prefix}/{policy_name}/dream_reward_ci"] = interval(
                rewards[row], settings.bootstrap_draws, settings.seed
            )
        print({name: value for name, value in summary.items() if name.startswith(prefix)}, flush=True)
    return summary


def main(
    run: Path,
    checkpoint: Path,
    train_caches: list[Path],
    train_frames: Path | None,
    caches: list[Path],
    frames: Path | None,
    settings: ControllerConfig,
) -> None:
    config = PretrainConfig.model_validate_json((run / "config.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bfloat16 = config.trainer.precision == "bf16"
    encoder_config = config.encoder.resolve(bfloat16=bfloat16)
    objective = restore_objective(config, encoder_config, checkpoint_weights(checkpoint, True), device)
    grid = config.model.spatial_grid[0]
    variants: tuple[TurnAudio, ...] = (
        ("true", "muted", "swapped") if config.objective.mode == "audio_visual" else ("true",)
    )
    encoder = JointEncoder(encoder_config, device).eval() if any(map(is_stream, [*train_caches, *caches])) else None
    training = []
    for cache in train_caches:
        source = open_source(cache, config, encoder_config, encoder)
        count = min(len(source[0]), settings.train_windows)
        training.append((Subset(source[0], range(count)), window_labels(source[2], train_frames).iloc[:count]))
    weights, bias, summary = fit_reward_probe(objective, training, grid, settings)
    probe = (weights, bias)
    print(summary, flush=True)
    inputs = [controller_inputs(objective, dataset, None, table, "true", grid, settings) for dataset, table in training]
    merged = ControllerInputs(
        video=torch.cat([part.video for part in inputs]),
        audio=torch.cat([part.audio for part in inputs]),
        recorded_turn=torch.cat([part.recorded_turn for part in inputs]),
        context_yaw_error=torch.cat([part.context_yaw_error for part in inputs]),
    )
    projection = fit_projection(merged, settings)
    cloned = behaviour_clone(project(merged, projection, settings), merged.recorded_turn, settings)
    evolved, history = evolve(
        objective,
        training[0][0],
        project(inputs[0], projection, settings),
        cloned,
        probe,
        grid,
        settings,
        bfloat16,
    )
    summary["dream/history"] = history
    policies = {"behaviour_clone": cloned, "dream": evolved}
    for cache in caches:
        dataset, swapped, windows = open_source(cache, config, encoder_config, encoder)
        assert "swapped" not in variants or swapped is not None, f"no swapped audio for {cache}"
        summary.update(
            evaluate_cache(
                objective,
                source_name(cache),
                dataset,
                swapped,
                window_labels(windows, frames),
                policies,
                projection,
                probe,
                grid,
                settings,
                variants,
                bfloat16,
            )
        )
    evaluation = "controller" if settings.tag is None else f"controller_{settings.tag}"
    torch.save(
        {"policies": policies, "projection": projection.__dict__, "probe": probe, "settings": settings.model_dump()},
        checkpoint / f"{evaluation}.pt",
    )
    save_summary(summary, checkpoint, evaluation, caches[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("checkpoint")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--train-caches", type=Path, nargs="+", required=True)
    parser.add_argument("--train-frames", type=Path)
    parser.add_argument("--caches", type=Path, nargs="+", required=True)
    parser.add_argument("--frames", type=Path)
    args = parser.parse_args()
    settings = ControllerConfig.model_validate(
        {name: yaml.safe_load(value) for name, value in (override.split("=", 1) for override in args.overrides)}
    )
    main(
        args.run,
        resolve_checkpoint(args.run, args.checkpoint),
        args.train_caches,
        args.train_frames,
        args.caches,
        args.frames,
        settings,
    )
