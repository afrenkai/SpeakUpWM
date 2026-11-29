import argparse
from pathlib import Path
import pandas
import torch
import yaml
from einops import repeat
from torch import Tensor
from torch.utils.data import Dataset
from data.control_types import ControlLayout
from data.encoded_windows import is_stream, open_source, source_name
from evals.action_inference import predict
from evals.direction_probe import auc, bootstrap, fit_probe
from evals.eval_types import TurnAnticipationConfig, TurnAudio
from evals.samples import resolve_checkpoint, save_summary
from evals.sound_turn import interval
from evals.turn_probe import pair_features, turn_features
from models.joint_encoder import JointEncoder
from planning.controller import clip_inputs
from training.objective import WorldModelObjective, checkpoint_weights, restore_objective
from training.training_types import PretrainConfig


def fit_turn_probes(
    caches: list[Path], anchor: int, settings: TurnAnticipationConfig
) -> dict[str, tuple[Tensor, Tensor]]:
    layout = ControlLayout()
    mouse_index = layout.keyboard_count + len(layout.mouse_buttons)
    parts = [
        turn_features(
            cache, anchor, list(settings.horizons), settings.max_shift, mouse_index, settings.degrees_per_count
        )
        for cache in caches
    ]
    features = {name: torch.cat([part[name] for part in parts]) for name in parts[0]}
    probes = {}
    for horizon in settings.horizons:
        degrees = features[f"h{horizon}/degrees"]
        kept = degrees.abs() >= settings.minimum_degrees
        labels = (degrees[kept] > 0).float()
        for kind in settings.kinds:
            name = f"h{horizon}/{kind}"
            probes[name] = fit_probe(
                features[name][kept], labels, settings.probe_weight_decay, settings.probe_iterations
            )
            print(f"{name}: trained on {int(kept.sum())} turns", flush=True)
    return probes


def raw_video(objective: WorldModelObjective, normalized: Tensor) -> Tensor:
    video = objective.normalizer.video
    return normalized * video.standard_deviation + video.mean


@torch.no_grad()
def clip_scores(
    objective: WorldModelObjective,
    dataset: Dataset,
    swapped: Dataset | None,
    variant: TurnAudio,
    probes: dict[str, tuple[Tensor, Tensor]],
    settings: TurnAnticipationConfig,
    bfloat16: bool,
) -> dict[str, Tensor]:
    context_steps = objective.context_steps
    device = objective.normalizer.video.mean.device
    generator = torch.Generator(device=device).manual_seed(settings.seed)
    rows: dict[str, list[Tensor]] = {}
    for index in range(len(dataset)):
        video, audio, actions = clip_inputs(objective, dataset, swapped, index, variant)
        target_steps = video.shape[1] - context_steps
        noise_video = torch.randn(
            (settings.n_futures, target_steps, *video.shape[2:]), generator=generator, device=device
        )
        noise_audio = torch.randn(
            (settings.n_futures, target_steps, audio.shape[-1]), generator=generator, device=device
        )
        controls = torch.zeros_like(actions)[None]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bfloat16):
            predicted = predict(
                objective,
                video,
                audio,
                controls,
                noise_video,
                noise_audio,
                settings.integration_steps,
                actions_present=False,
            )[0]
        futures = raw_video(objective, predicted.float())
        real = raw_video(objective, video[0])
        start = repeat(real[context_steps - 1], "patch feature -> future patch feature", future=settings.n_futures)
        for horizon in settings.horizons:
            predicted_pairs = pair_features(start, futures[:, horizon - 1], settings.max_shift)
            real_pairs = pair_features(
                real[context_steps - 1][None], real[context_steps - 1 + horizon][None], settings.max_shift
            )
            for kind in settings.kinds:
                weights, bias = (part.to(device) for part in probes[f"h{horizon}/{kind}"])
                rows.setdefault(f"h{horizon}/{kind}/predicted", []).append(
                    (predicted_pairs[kind] @ weights + bias).mean()
                )
                rows.setdefault(f"h{horizon}/{kind}/real", []).append((real_pairs[kind] @ weights + bias)[0])
        if index % 64 == 0:
            print(f"{variant} clip {index}/{len(dataset)}", flush=True)
    return {name: torch.stack(values).cpu() for name, values in rows.items()}


def describe(scores: Tensor, labels: Tensor, draws: int) -> dict[str, object]:
    low, high, area_low, area_high = bootstrap(scores, labels, draws)
    return {
        "accuracy": float(((scores > 0).float() == labels).float().mean()),
        "accuracy_ci": [low, high],
        "auc": auc(scores, labels),
        "auc_ci": [area_low, area_high],
    }


def evaluate_source(
    objective: WorldModelObjective,
    name: str,
    dataset: Dataset,
    swapped: Dataset | None,
    table: pandas.DataFrame,
    probes: dict[str, tuple[Tensor, Tensor]],
    variants: tuple[TurnAudio, ...],
    settings: TurnAnticipationConfig,
    bfloat16: bool,
) -> dict[str, object]:
    turn = torch.tensor(table.reaction_turn_degrees.to_numpy(), dtype=torch.float32)
    side = torch.tensor(table.context_yaw_error.to_numpy(), dtype=torch.float32)
    kept = turn.abs() >= settings.minimum_degrees
    labels = {"turn": (turn[kept] > 0).float(), "enemy_side": (side[kept] > 0).float()}
    summary: dict[str, object] = {f"{name}/clips": int(kept.sum())}
    scores: dict[str, dict[str, Tensor]] = {}
    for variant in variants:
        scores[variant] = {
            key: value[kept]
            for key, value in clip_scores(objective, dataset, swapped, variant, probes, settings, bfloat16).items()
        }
        for key, value in scores[variant].items():
            if key.endswith("/real") and variant != "true":
                continue
            for target, label in labels.items():
                for metric, result in describe(value, label, settings.bootstrap_draws).items():
                    summary[f"{name}/{variant}/{key}/{target}/{metric}"] = result
            if variant != "true" and key.endswith("/predicted"):
                truth = labels["turn"]
                correct = ((scores["true"][key] > 0).float() == truth).float()
                altered = ((value > 0).float() == truth).float()
                summary[f"{name}/{variant}/{key}/true_minus_accuracy"] = float((correct - altered).mean())
                summary[f"{name}/{variant}/{key}/true_minus_accuracy_ci"] = interval(
                    correct - altered, settings.bootstrap_draws, settings.seed
                )
                summary[f"{name}/{variant}/{key}/flipped"] = float(
                    ((scores["true"][key] > 0) != (value > 0)).float().mean()
                )
        print(
            {
                key: round(value, 3)
                for key, value in summary.items()
                if key.startswith(f"{name}/{variant}") and key.endswith(("turn/auc", "flipped"))
            },
            flush=True,
        )
    return summary


def main(
    run: Path, checkpoint: Path, train_caches: list[Path], sources: list[Path], settings: TurnAnticipationConfig
) -> None:
    config = PretrainConfig.model_validate_json((run / "config.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bfloat16 = config.trainer.precision == "bf16"
    encoder_config = config.encoder.resolve(bfloat16=bfloat16)
    objective = restore_objective(config, encoder_config, checkpoint_weights(checkpoint, True), device)
    probes = fit_turn_probes(train_caches, objective.context_steps - 1, settings)
    encoder = JointEncoder(encoder_config, device).eval() if any(map(is_stream, sources)) else None
    variants: tuple[TurnAudio, ...] = (
        ("true", "muted", "swapped") if config.objective.mode == "audio_visual" else ("true",)
    )
    summary: dict[str, object] = {}
    for source in sources:
        dataset, swapped, table = open_source(source, config, encoder_config, encoder)
        assert "swapped" not in variants or swapped is not None, f"no swapped audio for {source}"
        summary.update(
            evaluate_source(
                objective, source_name(source), dataset, swapped, table, probes, variants, settings, bfloat16
            )
        )
    evaluation = "turn_anticipation" if settings.tag is None else f"turn_anticipation_{settings.tag}"
    save_summary(summary, checkpoint, evaluation, sources[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("checkpoint")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--train-caches", type=Path, nargs="+", required=True)
    parser.add_argument("--caches", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    settings = TurnAnticipationConfig.model_validate(
        {name: yaml.safe_load(value) for name, value in (override.split("=", 1) for override in args.overrides)}
    )
    main(args.run, resolve_checkpoint(args.run, args.checkpoint), args.train_caches, args.caches, settings)
