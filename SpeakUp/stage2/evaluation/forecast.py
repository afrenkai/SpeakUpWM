"""Compare predictions for the same camera movement with and without recorded sound."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor
from SpeakUp.configs.loading import load_run_settings
from SpeakUp.configs.stage_2.stage_2_schema import StageTwoConfig
from SpeakUp.models.speakup import SpeakUp
from SpeakUp.models.world_model import sample_flow
from SpeakUp.stage2.data.sources import StageTwoSource
from SpeakUp.stage2.evaluation.bootstrap import cluster_bootstrap
from SpeakUp.stage2.models.spatial import pairwise_mae


def encode_case(clip: dict[str, Tensor], model: SpeakUp) -> tuple[Tensor, Tensor, Tensor]:
    """
    Encode all branches and move controls to the model device.

    @param: clip - Branches containing frames, audio and actions. (dict[str, Tensor])
    @param: model - Model providing the encoder and device. (SpeakUp)

    Returns:
        tuple[Tensor, Tensor, Tensor] - Normalized video, audio and controls on the model device.
    """
    device = model.audio_mask.device
    video, audio = model.encoder.encode_latents(clip["frames"].to(device), clip["waveform"].to(device))
    return *model.normalizer(video, audio), clip["actions"].to(device)


@torch.inference_mode()
@jaxtyped(typechecker=beartype)
def paired_audio_forecasts(
    model: SpeakUp,
    video: Float[Tensor, "#candidate time patch video_feature"],
    audio: Float[Tensor, "#candidate time audio_feature"],
    controls: Float[Tensor, "candidate time action"],
    seed: int,
    steps: int,
) -> tuple[
    Float[Tensor, "candidate future patch video_feature"], Float[Tensor, "candidate future patch video_feature"]
]:
    """
    Predict video for every candidate action with the opening audio enabled and muted.

    Use the first branch as the common opening. All candidates and both audio conditions start from the
    same video and audio noise, so random sampling cannot favor one turn.

    @param: model - Forecast model. (SpeakUp)
    @param: video - Patch features for the candidate branches. (Tensor)
    @param: audio - Aligned sound features. (Tensor)
    @param: controls - Controls spanning the opening and each proposed turn. (Tensor)
    @param: seed - Noise seed shared by all candidates. (int)
    @param: steps - Euler updates per forecast. (int)

    Returns:
        tuple[Tensor, Tensor] - Video predictions with observed audio and with audio masked, in that
        order.
    """
    context = model.context_steps
    candidates = len(controls)
    generator = torch.Generator(device=video.device).manual_seed(seed)
    video_noise = torch.randn(video[:1, context:].shape, generator=generator, device=video.device)
    audio_noise = torch.randn(audio[:1, context:].shape, generator=generator, device=audio.device)
    observed_audio = model.mask_context_audio(audio[:1, :context])
    objective = model.objective_config
    with torch.autocast(video.device.type, dtype=torch.bfloat16, enabled=video.is_cuda):
        stereo, muted = (
            sample_flow(
                model.predictor,
                video_noise.expand(candidates, -1, -1, -1),
                audio_noise.expand(candidates, -1, -1),
                video[:1, :context],
                hearing,
                steps,
                objective.time_shift,
                target_controls=controls[:, context:],
                context_controls=controls[:1, :context],
                audio_time_shift=objective.audio_time_shift,
            )[0]
            for hearing in (observed_audio, torch.zeros_like(observed_audio))
        )
    return stereo, muted


@torch.inference_mode()
def evaluate_panorama(model: SpeakUp, dataset: StageTwoSource, settings: StageTwoConfig) -> dict[str, object]:
    """
    Measure endpoint error and turn retrieval across scenes.

    At the last turning frame, compare each prediction to all three recorded views. The diagonal gives
    the errors for the requested turns. Retrieval counts how often the closest view is the requested
    one.

    @param: model - Model to evaluate. (SpeakUp)
    @param: dataset - Matched camera branches grouped by room. (StageTwoSource)
    @param: settings - Turn endpoint, solver and bootstrap settings. (StageTwoConfig)

    Returns:
        dict[str, object] - Endpoint errors, retrieval scores and room-level uncertainty estimates.
    """
    context = model.context_steps
    endpoint = settings.data.turn_steps - 1
    rooms = []
    errors: dict[str, list[float]] = defaultdict(list)
    retrieval: dict[str, list[float]] = defaultdict(list)
    for index in range(len(dataset)):
        clip = dataset[index]
        video, audio, controls = encode_case(clip, model)
        stereo, muted = paired_audio_forecasts(
            model, video, audio, controls, settings.fit.seed + index, settings.evaluation.euler_steps
        )
        target = video[:, context + endpoint]
        held = video[:1, context - 1].expand_as(target)
        rooms.append(int(clip["room"]))
        for name, prediction in (("stereo", stereo[:, endpoint]), ("muted", muted[:, endpoint]), ("hold", held)):
            distances = pairwise_mae(prediction, target)
            errors[name].append(float(distances.diagonal().mean()))
            matches = distances.argmin(dim=1) == torch.arange(len(target), device=target.device)
            retrieval[name].append(float(matches.float().mean()))
    interval, room_count = cluster_bootstrap(rooms, settings.fit.seed, settings.evaluation.bootstrap_draws)
    return {
        "cases": len(rooms),
        "rooms": room_count,
        "latent_metrics": {
            name: {"endpoint_mae": float(np.mean(values)), "retrieval": float(np.mean(retrieval[name]))}
            for name, values in errors.items()
        },
        "stereo_mae_reduction_95pct_room_interval": {
            name: interval(np.subtract(errors[name], errors["stereo"])) for name in ("muted", "hold")
        },
    }


@torch.inference_mode()
def evaluate_game_goals(model: SpeakUp, dataset: StageTwoSource, settings: StageTwoConfig) -> dict[str, object]:
    """
    Test whether the recorded controls best predict the last gameplay frame.

    Skip clips with too little movement. The margin is the better of the hold and reverse errors minus the
    recorded action's error. Only a strictly positive margin counts as a win.

    @param: model - Model to evaluate. (SpeakUp)
    @param: dataset - Gameplay clips with recorded controls. (StageTwoSource)
    @param: settings - Motion thresholds and solver settings. (StageTwoConfig)

    Returns:
        dict[str, object] - Case count, action labels, success counts and mean margins by audio condition.

    Raises:
        ValueError: If no held-out clip has enough movement to evaluate.
    """
    boundary = model.context_steps
    margins: dict[str, list[float]] = {"stereo": [], "muted": []}
    for index in range(len(dataset)):
        video, audio, controls = encode_case(dataset[index], model)
        actions = controls[:, boundary:, 1:]
        camera_motion = float(actions[..., :2].abs().sum())
        movement = float(actions[..., 2:].abs().sum())
        if camera_motion < settings.data.game_hold_degrees and movement < 1:
            continue
        candidates = controls.expand(3, -1, -1).clone()
        hold, reverse = candidates[1:, boundary:, 1:]
        hold.zero_()
        reverse.neg_()
        goal = video[0, -1]
        seed = settings.fit.seed + index
        stereo, muted = paired_audio_forecasts(model, video, audio, candidates, seed, settings.evaluation.euler_steps)
        for name, forecasts in (("stereo", stereo), ("muted", muted)):
            errors = (forecasts[:, -1] - goal).abs().mean(dim=(1, 2))
            margins[name].append(float(errors[1:].min() - errors[0]))
    cases = len(margins["stereo"])
    if not cases:
        raise ValueError("No held-out gameplay clips have known future movement.")
    return {
        "cases": cases,
        "candidate_actions": ["recorded", "hold", "reverse"],
        "successes": {name: sum(margin > 0 for margin in values) for name, values in margins.items()},
        "mean_margin": {name: float(np.mean(values)) for name, values in margins.items()},
    }


def evaluate_stage2(settings: StageTwoConfig, split: str = "test") -> None:
    """
    Print panorama and optional gameplay metrics.

    @param: settings - Checkpoint, datasets and evaluation parameters. (StageTwoConfig)
    @param: split - Partition to score. (str)

    Returns:
        None - The evaluation results are printed to standard output.
    """
    fitted = settings.fit.output
    model = SpeakUp.from_stage2_checkpoint(fitted, settings.fit.checkpoint).cuda()
    results = {
        "seed": settings.fit.seed,
        "euler_steps": settings.evaluation.euler_steps,
        "panorama": evaluate_panorama(model, StageTwoSource(f"panorama-{split}", settings), settings),
    }
    if split == "test" and "opencs2-test" in settings.data.source_clips:
        native = StageTwoSource("opencs2-test", settings)
        results["ordinary_gameplay"] = evaluate_game_goals(model, native, settings)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the action-conditioned DiT on held-out recordings.")
    parser.add_argument("config", type=Path)
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    args = parser.parse_args()
    settings = StageTwoConfig.model_validate(load_run_settings(args.config, args.overrides))
    evaluate_stage2(settings, args.split)
