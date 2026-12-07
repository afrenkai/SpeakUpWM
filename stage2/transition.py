import argparse
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
import torch
from beartype import beartype
from einops import rearrange
from jaxtyping import Float, jaxtyped
from safetensors.torch import load_file, load_model, save_model
from torch import Tensor
from torch.nn import functional
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset
from configs.loading import load_run_settings
from configs.schema import PretrainConfig
from stage2.configs.schema import TransitionConfig, TransitionFitConfig, TransitionRefinedRunConfig
from stage2.data.transition import (
    RecordedCameraTransitions,
    TransitionBatch,
    TransitionDataset,
    TransitionNormalization,
    shuffled_transition_batches,
)
from stage2.models.spatial import InverseCamera, pool_grid
from stage2.models.transition import TransitionPredictor


@dataclass(frozen=True)
class ForecastObjective:
    predicted_video: Tensor
    total: Tensor
    first_chunk: Tensor
    rollout: Tensor
    pairing: Tensor


def cycle_batches(loader: DataLoader) -> Iterator[dict[str, Tensor]]:
    while True:
        yield from loader


def paired_loss(prediction: Tensor, target: Tensor, groups: int, temperature: float) -> Tensor:
    predicted = rearrange(
        prediction[: 3 * groups, -1], "(group branch) patch feature -> group branch patch feature", branch=3
    )
    observed = rearrange(
        target[: 3 * groups, -1], "(group branch) patch feature -> group branch patch feature", branch=3
    )
    errors = (predicted[:, :, None] - observed[:, None]).abs().mean(dim=(-1, -2))
    labels = torch.arange(3, device=errors.device).expand(groups, -1).reshape(-1)
    return functional.cross_entropy(-errors.flatten(0, 1) / temperature, labels)


def forecast_objective(
    model: TransitionPredictor, batch: TransitionBatch, settings: TransitionFitConfig, paired_groups: int
) -> ForecastObjective:
    context, chunk = model.context, model.chunk
    video, audio, controls = batch.video, batch.audio, batch.controls
    group_keep = torch.rand(paired_groups, device=audio.device).repeat_interleave(3)
    single_keep = torch.rand(len(audio) - len(group_keep), device=audio.device)
    keep = torch.cat((group_keep, single_keep))[:, None, None] >= settings.audio_dropout
    observed_audio = audio[:, :context] * keep
    predicted_video, predicted_audio = model.rollout(
        video[:, :context], observed_audio, controls[:, :context], controls[:, context:]
    )
    target_video, target_audio = video[:, context:], audio[:, context:]
    first_chunk = functional.l1_loss(
        predicted_video[:, :chunk], target_video[:, :chunk]
    ) + settings.audio_weight * functional.l1_loss(predicted_audio[:, :chunk], target_audio[:, :chunk])
    rollout = functional.l1_loss(
        predicted_video[:, chunk:], target_video[:, chunk:]
    ) + settings.audio_weight * functional.l1_loss(predicted_audio[:, chunk:], target_audio[:, chunk:])
    pairing = (
        paired_loss(predicted_video[:, :chunk], target_video[:, :chunk], paired_groups, settings.pairing_temperature)
        + paired_loss(predicted_video, target_video, paired_groups, settings.pairing_temperature)
    ) / 2
    total = first_chunk + settings.rollout_weight * rollout + settings.pairing_weight * pairing
    return ForecastObjective(predicted_video, total, first_chunk, rollout, pairing)


def build_transition(
    settings: TransitionConfig, device: torch.device
) -> tuple[TransitionPredictor, TransitionNormalization]:
    checkpoint = settings.fit.checkpoint
    encoder = PretrainConfig.from_checkpoint(checkpoint).encoder
    torch.manual_seed(settings.fit.seed)
    normalizer = TransitionNormalization(checkpoint, encoder, settings.transition.model.grid).to(device)
    model = TransitionPredictor.from_config(settings, encoder).to(device)
    return model, normalizer


def initialize_transition(model: TransitionPredictor, configuration: TransitionFitConfig) -> None:
    checkpoint = configuration.warm_start
    if checkpoint is None:
        return
    if configuration.expand_control_projection:
        weights = load_file(checkpoint)
        controls = weights["controls.weight"]
        extra = model.controls.in_features - controls.shape[1]
        if extra <= 0:
            raise ValueError("The expanded action layout must append new input columns.")
        weights["controls.weight"] = functional.pad(controls, (0, extra))
        model.load_state_dict(weights)
    else:
        load_model(model, checkpoint)
    if model.camera is not None and not configuration.keep_video_projection:
        torch.nn.init.zeros_(model.video_delta.weight)
        torch.nn.init.zeros_(model.video_delta.bias)


def transition_loaders(
    settings: TransitionConfig,
) -> tuple[DataLoader[dict[str, Tensor]], DataLoader[dict[str, Tensor]]]:
    configuration = settings.transition
    width = len(settings.fit.recorded_controls.axis_scales)
    datasets: dict[int, list[TransitionDataset]] = {1: [], 3: []}
    for known, paths in ((True, settings.fit.caches), (False, settings.observational_caches)):
        for path in paths:
            branches = 3 if path.name.rsplit("-", 1)[0] in configuration.paired_sources else 1
            datasets[branches].append(TransitionDataset(path, known, width, branches))
    return (
        shuffled_transition_batches(datasets[1], configuration.single_batch, configuration.workers),
        shuffled_transition_batches(datasets[3], configuration.paired_batch, configuration.workers),
    )


def train_transition(settings: TransitionConfig) -> None:
    configuration = settings.transition
    if settings.data.forecast_steps != 2 * configuration.model.chunk:
        raise ValueError("Each cached future must contain exactly two training chunks.")
    checkpoint = settings.fit.checkpoint
    if configuration.output.resolve().is_relative_to(checkpoint.parent.resolve()):
        raise ValueError("Set a separate output directory for the transition predictor.")
    if configuration.warm_start is not None and configuration.output.resolve().is_relative_to(
        configuration.warm_start.parent.resolve()
    ):
        raise ValueError("Set an output directory outside the warm-start checkpoint directory.")
    device = torch.device("cuda")
    model, normalizer = build_transition(settings, device)
    initialize_transition(model, configuration)
    single_loader, pair_loader = transition_loaders(settings)
    print(
        f"Training on {len(single_loader.dataset)} individual clips and {len(pair_loader.dataset)} matched triplets. "
        f"Trainable parameters {sum(parameter.numel() for parameter in model.parameters())}.",
        flush=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=configuration.learning_rate, fused=True)
    steps = max(len(single_loader), len(pair_loader))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps * configuration.epochs)
    for epoch in range(configuration.epochs):
        single_batches, paired_batches = cycle_batches(single_loader), cycle_batches(pair_loader)
        for step in range(1, steps + 1):
            paired, individual = next(paired_batches), next(single_batches)
            batch = normalizer.normalize_groups(paired, individual)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                objective = forecast_objective(model, batch, configuration, len(paired["video"]))
            objective.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step == 1 or step % 50 == 0 or step == steps:
                print(
                    f"Epoch {epoch + 1} step {step}/{steps}: "
                    f"loss {objective.total.item():.4f}, teacher {objective.first_chunk.item():.4f}, "
                    f"rollout {objective.rollout.item():.4f}, pairing {objective.pairing.item():.4f}",
                    flush=True,
                )
    configuration.output.mkdir(parents=True, exist_ok=True)
    (configuration.output / "config.json").write_text(settings.model_dump_json(indent=2) + "\n")
    temporary = configuration.output / "transition.partial"
    save_model(model, temporary)
    temporary.replace(configuration.output / "transition.safetensors")


@torch.no_grad()
def recorded_features(
    inverse: InverseCamera,
    normalizer: TransitionNormalization,
    paths: tuple[Path, ...],
    context: int,
    chunk: int,
    settings: TransitionRefinedRunConfig,
) -> tuple[Tensor, Tensor]:
    source = ConcatDataset([RecordedCameraTransitions(path, context, chunk) for path in paths])
    device = next(inverse.parameters()).device
    loader = DataLoader(source, batch_size=settings.refinement.inverse_batch, num_workers=settings.transition.workers)
    features, turns = [], []
    for batch in loader:
        video = pool_grid(normalizer.video(batch["video"].to(device).float()), normalizer.grid)
        features.append(inverse.correspondences(video[:, 0], video[:, 1]).cpu())
        turns.append(batch["turn"].float())
    return torch.cat(features), torch.cat(turns)


def fit_inverse(
    inverse: InverseCamera,
    train: tuple[Tensor, Tensor],
    validation: tuple[Tensor, Tensor],
    settings: TransitionRefinedRunConfig,
) -> dict[str, int | float]:
    configuration = settings.refinement
    device = next(inverse.parameters()).device
    scale = max(settings.data.training_turn_degrees)
    features, degrees = train
    loader = DataLoader(TensorDataset(features, degrees / scale), batch_size=configuration.inverse_batch, shuffle=True)
    optimizer = torch.optim.AdamW(inverse.parameters(), lr=configuration.inverse_learning_rate)
    for epoch in range(configuration.inverse_epochs):
        for matches, turn in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = inverse.readout(matches.to(device)).squeeze(-1)
            functional.smooth_l1_loss(prediction, turn.to(device)).backward()
            optimizer.step()
        if epoch == configuration.inverse_epochs - 1:
            print(f"Fit the inverse readout on {len(features)} recorded transitions.", flush=True)
    inverse.eval().requires_grad_(False)
    features, recorded = validation
    with torch.no_grad():
        predicted = inverse.readout(features.to(device)).squeeze(-1).cpu() * scale
    moving = recorded != 0
    return {
        "train_transitions": len(train[0]),
        "validation_transitions": len(recorded),
        "turning_transitions": int(moving.sum()),
        "mae_degrees": float((predicted - recorded).abs().mean()),
        "zero_motion_mae_degrees": float(recorded.abs().mean()),
        "turn_sign_accuracy": float((predicted[moving].sign() == recorded[moving].sign()).float().mean()),
    }


@jaxtyped(typechecker=beartype)
def pair_effect_loss(
    predicted: Float[Tensor, "batch time patch feature"], recorded: Float[Tensor, "batch time patch feature"]
) -> Float[Tensor, ""]:
    guessed = rearrange(predicted, "(group branch) time patch feature -> group branch time patch feature", branch=3)
    observed = rearrange(recorded, "(group branch) time patch feature -> group branch time patch feature", branch=3)
    return functional.l1_loss(guessed[:, ::2] - guessed[:, 1:2], observed[:, ::2] - observed[:, 1:2])


def refine_transition(settings: TransitionRefinedRunConfig) -> None:
    fit, refinement = settings.transition, settings.refinement
    checkpoint = settings.fit.checkpoint
    if any(fit.output.resolve().is_relative_to(path.resolve()) for path in (checkpoint.parent, refinement.warm_start)):
        raise ValueError("Set an output directory outside both source checkpoint directories.")
    if settings.data.forecast_steps != 2 * fit.model.chunk:
        raise ValueError("Each cached future must contain exactly two training chunks.")
    fit.output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    model, normalizer = build_transition(settings, device)
    load_model(model, refinement.warm_start / "transition.safetensors")
    inverse = InverseCamera(fit.model.grid, refinement.inverse_width).to(device)
    context, chunk = model.context, model.chunk
    chunk_endpoints = slice(chunk - 1, None, chunk)
    paths = tuple(path for path in settings.fit.caches if path.name.rsplit("-", 1)[0] in fit.paired_sources)
    train = recorded_features(inverse, normalizer, paths, context, chunk, settings)
    validation = recorded_features(inverse, normalizer, (refinement.validation,), context, chunk, settings)
    inverse_metrics = fit_inverse(inverse, train, validation, settings)
    report = json.dumps(inverse_metrics, indent=2) + "\n"
    (fit.output / "inverse-validation.json").write_text(report)
    print(report, flush=True)
    if not (
        inverse_metrics["turn_sign_accuracy"] >= refinement.minimum_sign_accuracy
        and inverse_metrics["mae_degrees"] < inverse_metrics["zero_motion_mae_degrees"]
    ):
        raise RuntimeError("The inverse readout did not meet its validation targets.")
    save_model(inverse, fit.output / "inverse-camera.safetensors")

    width = len(settings.fit.recorded_controls.axis_scales)
    loader = shuffled_transition_batches(
        [TransitionDataset(path, True, width, 3) for path in paths], fit.paired_batch, fit.workers
    )
    print(f"Refining the forecaster on {len(loader.dataset)} matched triplets from real video.", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=fit.learning_rate, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(loader) * fit.epochs)
    scale = max(settings.data.training_turn_degrees)
    for epoch in range(fit.epochs):
        for step, paired in enumerate(loader, 1):
            batch = normalizer.normalize_groups(paired)
            recorded_future = batch.video[:, context:]
            turn = batch.controls[:, context : context + chunk, 1].sum(dim=1) / scale
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                objective = forecast_objective(model, batch, fit, len(paired["video"]))
                difference = pair_effect_loss(
                    objective.predicted_video[:, chunk_endpoints], recorded_future[:, chunk_endpoints]
                )
            # The readout is frozen. Keep the gradient through its predicted endpoint.
            estimated = inverse(batch.video[:, context - 1], objective.predicted_video[:, chunk - 1])
            motion = functional.smooth_l1_loss(estimated, turn)
            loss = objective.total + refinement.difference_weight * difference + refinement.inverse_weight * motion
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step == 1 or step % 50 == 0 or step == len(loader):
                print(
                    f"Epoch {epoch + 1} step {step}/{len(loader)}: loss {loss.item():.4f}, "
                    f"teacher {objective.first_chunk.item():.4f}, rollout {objective.rollout.item():.4f}, "
                    f"ranking {objective.pairing.item():.4f}, "
                    f"difference {difference.item():.4f}, inverse {motion.item():.4f}",
                    flush=True,
                )
    (fit.output / "config.json").write_text(settings.model_dump_json(indent=2, exclude={"refinement"}) + "\n")
    (fit.output / "refinement-config.json").write_text(refinement.model_dump_json(indent=2) + "\n")
    temporary = fit.output / "transition.partial"
    save_model(model, temporary)
    temporary.replace(fit.output / "transition.safetensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--refine", action="store_true", help="Refine a trained transition with recorded camera turns.")
    args = parser.parse_args()
    settings = load_run_settings(args.config, args.overrides)
    if args.refine:
        refine_transition(TransitionRefinedRunConfig.model_validate(settings))
    else:
        train_transition(TransitionConfig.model_validate(settings))
