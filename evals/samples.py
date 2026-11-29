import json
from pathlib import Path
import torch
from einops import rearrange, repeat
from torch import Tensor
from transformers.trainer_utils import get_last_checkpoint
from evals.eval_types import AudioVariant
from training.objective import WorldModelObjective
from transport.solvers import solve_flow_map


def context_audio_variant(
    objective: WorldModelObjective, audio: Tensor, variant: AudioVariant, swap: Tensor | None
) -> Tensor:
    context = objective.context_steps + objective.audio_history_steps
    match variant:
        case "true":
            return audio
        case "muted":
            replacement = objective.normalizer.audio.mean.to(audio).expand_as(audio)
        case "shuffled":
            replacement = audio[torch.roll(torch.arange(audio.shape[0], device=audio.device), 1)]
        case "swapped":
            assert swap is not None and swap.shape == audio.shape, "swapped audio needs a matching swap cache"
            replacement = swap.to(audio)
    return torch.cat((replacement[:, :context], audio[:, context:]), dim=1)


def kept_steps(name: str, steps: int, history_steps: int) -> int:
    return steps + history_steps if name == "audio" else steps


@torch.no_grad()
def rollout(
    objective: WorldModelObjective,
    batch: dict[str, Tensor],
    integration_steps: int,
    seed: int,
) -> dict[str, Tensor]:
    video = objective.normalizer.normalize_video(batch["video"].float())
    audio = objective.prepare_audio(objective.normalizer.normalize_audio(batch["audio"].float()))
    context_steps = objective.context_steps
    audio_context_steps = context_steps + objective.audio_history_steps
    conditioned = objective.encode_actions(batch["actions"], batch["action_present"])
    context_video, context_audio = objective.silence(video[:, :context_steps], audio[:, :audio_context_steps])
    generator = torch.Generator(device=video.device).manual_seed(seed)
    noise_video = torch.randn(video[:, context_steps:].shape, generator=generator, device=video.device)
    noise_audio = torch.randn(audio[:, audio_context_steps:].shape, generator=generator, device=video.device)
    sampled_video, sampled_audio = solve_flow_map(
        objective.predictor,
        noise_video,
        noise_audio,
        context_video,
        context_audio,
        conditioned[:, context_steps:],
        objective.transport.time_grid(integration_steps, noise_video),
        conditioned[:, :context_steps],
    )
    return {
        "context_video": context_video,
        "context_audio": objective.scored_audio(audio[:, objective.audio_history_steps : audio_context_steps]),
        "true_video": video[:, context_steps:],
        "true_audio": objective.scored_audio(audio[:, audio_context_steps:]),
        "predicted_video": objective.transport.video_frames(sampled_video, context_video),
        "predicted_audio": objective.scored_audio(sampled_audio),
    }


def resolve_checkpoint(run: Path, checkpoint: str) -> Path:
    if checkpoint != "latest":
        return Path(checkpoint)
    latest = get_last_checkpoint(str(run))
    assert latest is not None, f"no checkpoint in {run}"
    return Path(latest)


def save_summary(summary: dict[str, object], checkpoint: Path, evaluation: str, cache: Path) -> None:
    path = checkpoint / f"{evaluation}_{cache.parent.parent.name}_{cache.name}.json"
    path.write_text(json.dumps(summary, indent=1))
    print(f"saved {path}", flush=True)


def ensemble_crps(samples: Tensor, target: Tensor) -> Tensor:
    n_futures = samples.shape[0]
    skill = (samples - target).abs().mean(dim=0)
    ordered = samples.sort(dim=0).values
    ranks = torch.arange(1, n_futures + 1, device=samples.device, dtype=samples.dtype)
    weights = (2 * ranks - n_futures - 1).view(n_futures, *([1] * (samples.dim() - 1)))
    dispersion = (weights * ordered).sum(dim=0) / (n_futures * n_futures)
    return skill - dispersion


@torch.no_grad()
def ensemble_errors(
    objective: WorldModelObjective,
    batch: dict[str, Tensor],
    n_futures: int,
    integration_steps: int,
    seed: int,
) -> dict[str, Tensor]:
    batch = {name: batch[name] for name in ("video", "audio", "actions", "action_present")}
    clips = batch["video"].shape[0]
    repeated = {
        name: repeat(tensor, "clip ... -> (future clip) ...", future=n_futures) for name, tensor in batch.items()
    }
    result = {name: tensor.float() for name, tensor in rollout(objective, repeated, integration_steps, seed).items()}
    totals: dict[str, Tensor] = {}
    for modality, reduce in (("video", (0, 2, 3)), ("audio", (0, 2))):
        predicted = rearrange(result[f"predicted_{modality}"], "(future clip) ... -> future clip ...", future=n_futures)
        target = result[f"true_{modality}"][:clips]
        persistence = result[f"context_{modality}"][:clips, -1:].expand_as(target)
        future_errors = (predicted - target).square().mean(dim=tuple(axis + 1 for axis in reduce[1:]))
        ensemble_mean = predicted.mean(dim=0)
        spread = predicted.var(dim=0, unbiased=True).mean(dim=reduce).sqrt()
        skill = (ensemble_mean - target).square().mean(dim=reduce).sqrt()
        totals[f"{modality}_crps"] = ensemble_crps(predicted, target).mean(dim=reduce)
        totals[f"{modality}_copy_mae"] = (persistence - target).abs().mean(dim=reduce)
        totals[f"{modality}_copy_mse"] = (persistence - target).square().mean(dim=reduce)
        totals[f"{modality}_single_mse"] = future_errors.mean(dim=(0, 1))
        totals[f"{modality}_best_of_n_mse"] = future_errors.min(dim=0).values.mean(dim=0)
        totals[f"{modality}_ensemble_mean_mse"] = skill.square()
        totals[f"{modality}_spread"] = spread * ((n_futures + 1) / n_futures) ** 0.5 / skill
    return totals


def ensemble_metrics(errors: dict[str, Tensor], prefix: str) -> dict[str, float]:
    metrics = {}
    for modality in ("video", "audio"):
        copy_mse = errors[f"{modality}_copy_mse"].mean()
        metrics[f"{prefix}/{modality}_crps_vs_copy"] = (
            errors[f"{modality}_crps"].mean() / errors[f"{modality}_copy_mae"].mean()
        ).item()
        for name in ("single_mse", "best_of_n_mse", "ensemble_mean_mse"):
            metrics[f"{prefix}/{modality}_{name}_vs_copy"] = (errors[f"{modality}_{name}"].mean() / copy_mse).item()
        spread = errors[f"{modality}_spread"]
        third = max(spread.shape[0] // 3, 1)
        metrics[f"{prefix}/{modality}_spread_skill_early"] = spread[:third].mean().item()
        metrics[f"{prefix}/{modality}_spread_skill_late"] = spread[-third:].mean().item()
    return metrics
