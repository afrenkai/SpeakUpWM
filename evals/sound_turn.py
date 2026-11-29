import argparse
from pathlib import Path
import pandas
import torch
import yaml
from beartype import beartype
from einops import rearrange, reduce
from jaxtyping import Float, jaxtyped
from torch import Tensor
from data.control_types import ControlLayout
from data.latent_cache import CachedClipDataset
from evals.action_inference import predict
from evals.direction_probe import auc, fit_probe
from evals.eval_types import SoundTurnConfig, TurnAudio
from evals.samples import context_audio_variant, kept_steps, resolve_checkpoint, save_summary
from training.objective import WorldModelObjective, checkpoint_weights, restore_objective
from training.training_types import PretrainConfig


@jaxtyped(typechecker=beartype)
def frame_features(
    video: Float[Tensor, "*frames patch feature"], grid: int, center: int
) -> Float[Tensor, "*frames pooled"]:
    patches = rearrange(video, "... (row column) feature -> ... row column feature", row=grid)
    low = (grid - center) // 2
    middle = patches[..., low : low + center, low : low + center, :]
    return torch.cat(
        (
            reduce(patches, "... row column feature -> ... feature", "mean"),
            reduce(middle, "... row column feature -> ... feature", "mean"),
        ),
        dim=-1,
    )


def clip_frames(
    objective: WorldModelObjective,
    dataset: CachedClipDataset,
    clips: int,
    steps: tuple[int, ...],
    grid: int,
    center: int,
) -> Tensor:
    device = objective.normalizer.video.mean.device
    rows = []
    for index in range(min(clips, len(dataset))):
        video = dataset[index]["video"][list(steps)].to(device).float()
        rows.append(frame_features(objective.normalizer.normalize_video(video), grid, center).cpu())
    return torch.cat(rows)


@jaxtyped(typechecker=beartype)
def mirrored_controls(
    actions: Float[Tensor, "time control"], context_steps: int, mouse_index: int, strafe: tuple[int, int]
) -> Float[Tensor, "time control"]:
    flipped = actions.clone()
    left, right = strafe
    flipped[context_steps:, [left, right]] = actions[context_steps:, [right, left]]
    flipped[context_steps:, mouse_index] = -actions[context_steps:, mouse_index]
    return flipped


def interval(values: Tensor, draws: int, seed: int) -> list[float]:
    generator = torch.Generator().manual_seed(seed)
    index = torch.randint(values.numel(), (draws, values.numel()), generator=generator)
    means = values[index].mean(dim=1)
    return [float(means.quantile(0.025)), float(means.quantile(0.975))]


@torch.no_grad()
def candidate_margins(
    objective: WorldModelObjective,
    dataset: CachedClipDataset,
    swapped: CachedClipDataset,
    variant: TurnAudio,
    probe: tuple[Tensor, Tensor],
    grid: int,
    settings: SoundTurnConfig,
    bfloat16: bool,
) -> tuple[Tensor, Tensor]:
    layout = ControlLayout()
    mouse_index = layout.keyboard_count + len(layout.mouse_buttons)
    context_steps = objective.context_steps
    device = objective.normalizer.video.mean.device
    weights, bias = probe[0].to(device), probe[1].to(device)
    generator = torch.Generator(device=device).manual_seed(settings.seed)
    margins, turns = [], []
    for index in range(len(dataset)):
        clip = {name: tensor.to(device).float() for name, tensor in dataset[index].items()}
        steps = clip["video"].shape[0]
        clip = {
            name: tensor[-kept_steps(name, steps, objective.audio_history_steps) :] if tensor.dim() else tensor
            for name, tensor in clip.items()
        }
        replacement = swapped[index]["audio"][-clip["audio"].shape[0] :].to(device).float()
        audio = context_audio_variant(objective, clip["audio"][None], variant, replacement[None])
        video = objective.normalizer.normalize_video(clip["video"][None])
        audio = objective.prepare_audio(objective.normalizer.normalize_audio(audio))
        actions = clip["actions"]
        candidates = torch.stack(
            (actions, mirrored_controls(actions, context_steps, mouse_index, settings.strafe_keys))
        )
        noise_video = torch.randn(
            (settings.n_futures, steps - context_steps, *video.shape[2:]), generator=generator, device=device
        )
        noise_audio = torch.randn(
            (settings.n_futures, steps - context_steps, audio.shape[-1]), generator=generator, device=device
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bfloat16):
            predicted = predict(
                objective, video, audio, candidates, noise_video, noise_audio, settings.integration_steps
            )[0]
        logits = frame_features(predicted.float(), grid, settings.center_patches) @ weights + bias
        scores = reduce(logits, "(candidate future) time -> candidate", "mean", future=settings.n_futures)
        margins.append(scores[0] - scores[1])
        turns.append(-actions[context_steps:, mouse_index].sum() * settings.degrees_per_count)
        if index % 64 == 0:
            print(f"{variant} clip {index}/{len(dataset)} margin {float(margins[-1]):.4f}", flush=True)
    return torch.stack(margins).cpu(), torch.stack(turns).cpu()


def main(
    run: Path, checkpoint: Path, probe_cache: Path, caches: list[Path], none_cache: Path, settings: SoundTurnConfig
) -> None:
    config = PretrainConfig.model_validate_json((run / "config.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bfloat16 = config.trainer.precision == "bf16"
    encoder_config = config.encoder.resolve(bfloat16=bfloat16)
    objective = restore_objective(config, encoder_config, checkpoint_weights(checkpoint, True), device)
    grid, center = config.model.spatial_grid[0], settings.center_patches
    probe_set = CachedClipDataset(probe_cache)
    positives = clip_frames(objective, probe_set, settings.probe_clips, settings.positive_steps, grid, center)
    negatives = clip_frames(objective, probe_set, settings.probe_clips, settings.negative_steps, grid, center)
    features = torch.cat((positives, negatives))
    labels = torch.cat((torch.ones(len(positives)), torch.zeros(len(negatives))))
    weights, bias = fit_probe(features, labels, settings.weight_decay, settings.probe_iterations)
    summary: dict[str, object] = {"probe_frames": int(labels.numel())}
    held_out = CachedClipDataset(caches[0])
    held_positive = clip_frames(objective, held_out, len(held_out), settings.positive_steps, grid, center) @ weights
    held_negative = clip_frames(objective, held_out, len(held_out), settings.negative_steps, grid, center) @ weights
    background = (
        clip_frames(objective, CachedClipDataset(none_cache), len(held_out), settings.positive_steps, grid, center)
        @ weights
    )
    summary["probe/auc_vs_context"] = auc(
        torch.cat((held_positive, held_negative)),
        torch.cat((torch.ones(len(held_positive)), torch.zeros(len(held_negative)))),
    )
    summary["probe/auc_vs_background"] = auc(
        torch.cat((held_positive, background)),
        torch.cat((torch.ones(len(held_positive)), torch.zeros(len(background)))),
    )
    print(summary, flush=True)
    variants = settings.audio_variants if config.objective.mode == "audio_visual" else ("true",)
    for cache in caches:
        swapped_cache = cache.parent / f"{cache.name}_swapped"
        windows = pandas.read_parquet(cache / "windows.parquet")
        swapped_windows = pandas.read_parquet(swapped_cache / "windows.parquet")
        assert windows[["media_id", "start"]].equals(swapped_windows[["media_id", "start"]]), "swapped cache misaligned"
        enemy_left = torch.tensor(windows.context_yaw_error.to_numpy() > 0)
        dataset, swapped = CachedClipDataset(cache), CachedClipDataset(swapped_cache)
        chosen: dict[str, Tensor] = {}
        for variant in variants:
            margins, turns = candidate_margins(
                objective, dataset, swapped, variant, (weights, bias), grid, settings, bfloat16
            )
            turning = turns.abs() >= settings.minimum_turn_degrees
            toward = (turns > 0) == enemy_left
            picked_toward = ((margins > 0) == toward).float()
            chosen[variant] = picked_toward[turning]
            prefix = f"{cache.name}/{variant}"
            summary[f"{prefix}/clips"] = int(turning.sum())
            summary[f"{prefix}/recorded_turn_toward"] = float(toward[turning].float().mean())
            summary[f"{prefix}/chose_toward"] = float(chosen[variant].mean())
            summary[f"{prefix}/chose_toward_ci"] = interval(chosen[variant], settings.bootstrap_draws, settings.seed)
            summary[f"{prefix}/margin"] = float(margins[turning].mean())
            summary[f"{prefix}/margins"] = margins.tolist()
            summary[f"{prefix}/turn_degrees"] = turns.tolist()
            if variant != "true":
                difference = chosen["true"] - chosen[variant]
                summary[f"{prefix}/true_minus"] = float(difference.mean())
                summary[f"{prefix}/true_minus_ci"] = interval(difference, settings.bootstrap_draws, settings.seed)
                summary[f"{prefix}/changed_choice"] = float((difference != 0).float().mean())
            print(
                f"{prefix}: n {int(turning.sum())} chose_toward {summary[f'{prefix}/chose_toward']:.3f} "
                f"{summary[f'{prefix}/chose_toward_ci']}",
                flush=True,
            )
    save_summary(summary, checkpoint, "sound_turn" if settings.tag is None else f"sound_turn_{settings.tag}", caches[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("checkpoint")
    parser.add_argument("probe_cache", type=Path)
    parser.add_argument("none_cache", type=Path)
    parser.add_argument("--caches", type=Path, nargs="+", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    settings = SoundTurnConfig.model_validate(
        {name: yaml.safe_load(value) for name, value in (override.split("=", 1) for override in args.overrides)}
    )
    main(
        args.run,
        resolve_checkpoint(args.run, args.checkpoint),
        args.probe_cache,
        args.caches,
        args.none_cache,
        settings,
    )
