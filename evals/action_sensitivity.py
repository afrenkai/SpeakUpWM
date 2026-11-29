import argparse
from pathlib import Path
import torch
import yaml
from einops import reduce
from torch import Tensor
from torch.utils.data import Dataset
from data.control_types import ControlLayout
from data.encoded_windows import is_stream, open_source, source_name
from evals.action_inference import predict
from evals.eval_types import ActionSensitivityConfig, TurnAudio
from evals.samples import context_audio_variant, kept_steps, resolve_checkpoint, save_summary
from evals.sound_turn import frame_features, interval, mirrored_controls
from models.joint_encoder import JointEncoder
from training.objective import WorldModelObjective, checkpoint_weights, restore_objective
from training.training_types import PretrainConfig


@torch.no_grad()
def clip_errors(
    objective: WorldModelObjective,
    dataset: Dataset,
    swapped: Dataset | None,
    variant: TurnAudio,
    grid: int,
    settings: ActionSensitivityConfig,
    bfloat16: bool,
    guidance: float,
) -> dict[str, Tensor]:
    layout = ControlLayout()
    mouse_index = layout.keyboard_count + len(layout.mouse_buttons)
    context_steps = objective.context_steps
    device = objective.normalizer.video.mean.device
    generator = torch.Generator(device=device).manual_seed(settings.seed)
    rows: dict[str, list[Tensor]] = {
        name: [] for name in ("latent", "pooled", "latent_steps", "action_gap", "future_spread", "turn")
    }
    for index in range(len(dataset)):
        clip = {name: tensor.to(device).float() for name, tensor in dataset[index].items()}
        donor = dataset[(index + len(dataset) // 2) % len(dataset)]["actions"].to(device).float()
        steps = clip["video"].shape[0]
        clip = {
            name: tensor[-kept_steps(name, steps, objective.audio_history_steps) :] if tensor.dim() else tensor
            for name, tensor in clip.items()
        }
        replacement = None if swapped is None else swapped[index]["audio"][-clip["audio"].shape[0] :][None]
        audio = context_audio_variant(objective, clip["audio"][None], variant, replacement)
        video = objective.normalizer.normalize_video(clip["video"][None])
        audio = objective.prepare_audio(objective.normalizer.normalize_audio(audio))
        actions = clip["actions"]
        other = torch.cat((actions[:context_steps], donor[-actions.shape[0] :][context_steps:]))
        candidates = torch.stack(
            (actions, mirrored_controls(actions, context_steps, mouse_index, settings.strafe_keys), other)
        )
        noise_video = torch.randn(
            (settings.n_futures, steps - context_steps, *video.shape[2:]), generator=generator, device=device
        )
        noise_audio = torch.randn(
            (settings.n_futures, steps - context_steps, audio.shape[-1]), generator=generator, device=device
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bfloat16):
            predicted = predict(
                objective, video, audio, candidates, noise_video, noise_audio, settings.integration_steps, guidance
            )[0].float()
        target = video[:, context_steps:].float()
        squared = (predicted - target).square()
        rows["latent"].append(
            reduce(squared, "(candidate future) time patch feature -> candidate", "mean", future=settings.n_futures)
        )
        rows["latent_steps"].append(
            reduce(
                squared, "(candidate future) time patch feature -> candidate time", "mean", future=settings.n_futures
            )
        )
        pooled = frame_features(predicted, grid, settings.center_patches)
        pooled_target = frame_features(target, grid, settings.center_patches)
        rows["pooled"].append(
            reduce(
                (pooled - pooled_target).square(),
                "(candidate future) time feature -> candidate",
                "mean",
                future=settings.n_futures,
            )
        )
        grouped = reduce(
            predicted,
            "(candidate future) time patch feature -> candidate time patch feature",
            "mean",
            future=settings.n_futures,
        )
        rows["action_gap"].append((grouped[0] - grouped[1]).square().mean())
        recorded = predicted[: settings.n_futures]
        rows["future_spread"].append((recorded - grouped[0]).square().mean())
        rows["turn"].append(-actions[context_steps:, mouse_index].sum() * settings.degrees_per_count)
        if index % 64 == 0:
            print(f"clip {index}/{len(dataset)} latent {rows['latent'][-1].tolist()}", flush=True)
    return {name: torch.stack(values).cpu() for name, values in rows.items()}


def describe(errors: dict[str, Tensor], keep: Tensor, settings: ActionSensitivityConfig) -> dict[str, object]:
    summary: dict[str, object] = {"clips": int(keep.sum())}
    for space in ("latent", "pooled"):
        values = errors[space][keep]
        for column, name in ((1, "mirrored"), (2, "other")):
            closer = (values[:, 0] < values[:, column]).float()
            relative = (values[:, column] - values[:, 0]) / values[:, 0]
            summary[f"{space}/recorded_beats_{name}"] = float(closer.mean())
            summary[f"{space}/recorded_beats_{name}_ci"] = interval(closer, settings.bootstrap_draws, settings.seed)
            summary[f"{space}/relative_gain_vs_{name}"] = float(relative.mean())
            summary[f"{space}/relative_gain_vs_{name}_ci"] = interval(relative, settings.bootstrap_draws, settings.seed)
        summary[f"{space}/error"] = values.mean(dim=0).tolist()
    steps = errors["latent_steps"][keep]
    summary["latent/relative_gain_vs_mirrored_by_step"] = ((steps[:, 1] - steps[:, 0]) / steps[:, 0]).mean(0).tolist()
    summary["action_gap"] = float(errors["action_gap"][keep].mean())
    summary["future_spread"] = float(errors["future_spread"][keep].mean())
    summary["gap_over_spread"] = summary["action_gap"] / summary["future_spread"]
    return summary


def main(run: Path, checkpoint: Path, caches: list[Path], settings: ActionSensitivityConfig) -> None:
    config = PretrainConfig.model_validate_json((run / "config.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bfloat16 = config.trainer.precision == "bf16"
    encoder_config = config.encoder.resolve(bfloat16=bfloat16)
    objective = restore_objective(config, encoder_config, checkpoint_weights(checkpoint, True), device)
    grid = config.model.spatial_grid[0]
    variants = settings.audio_variants if config.objective.mode == "audio_visual" else ("true",)
    summary: dict[str, object] = {}
    encoder = JointEncoder(encoder_config, device).eval() if any(map(is_stream, caches)) else None
    for cache in caches:
        source = open_source(cache, config, encoder_config, encoder)
        dataset, swapped = source[0], source[1]
        assert "swapped" not in variants or swapped is not None, f"no swapped audio for {cache}"
        for guidance in settings.guidance:
            gains: dict[str, Tensor] = {}
            for variant in variants:
                errors = clip_errors(objective, dataset, swapped, variant, grid, settings, bfloat16, guidance)
                turning = errors["turn"].abs() >= settings.minimum_turn_degrees
                prefix = f"{source_name(cache)}/guidance{guidance:g}/{variant}"
                for subset, keep in (("all", torch.ones_like(turning)), ("turning", turning)):
                    for name, value in describe(errors, keep, settings).items():
                        summary[f"{prefix}/{subset}/{name}"] = value
                gains[variant] = ((errors["latent"][:, 1] - errors["latent"][:, 0]) / errors["latent"][:, 0])[turning]
                summary[f"{prefix}/turning/gains"] = gains[variant].tolist()
                if variant != "true":
                    difference = gains["true"] - gains[variant]
                    summary[f"{prefix}/turning/true_minus_gain"] = float(difference.mean())
                    summary[f"{prefix}/turning/true_minus_gain_ci"] = interval(
                        difference, settings.bootstrap_draws, settings.seed
                    )
                print({name: value for name, value in summary.items() if name.startswith(prefix)}, flush=True)
    evaluation = "action_sensitivity" if settings.tag is None else f"action_sensitivity_{settings.tag}"
    save_summary(summary, checkpoint, evaluation, caches[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("checkpoint")
    parser.add_argument("--caches", type=Path, nargs="+", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    settings = ActionSensitivityConfig.model_validate(
        {name: yaml.safe_load(value) for name, value in (override.split("=", 1) for override in args.overrides)}
    )
    main(args.run, resolve_checkpoint(args.run, args.checkpoint), args.caches, settings)
