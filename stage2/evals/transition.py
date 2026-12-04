import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from math import isqrt
from pathlib import Path
import numpy as np
import torch
from beartype import beartype
from jaxtyping import Float, Shaped, jaxtyped
from safetensors.torch import load_model
from torch import Tensor
from configs.loading import load_run_settings
from configs.schema import PretrainConfig
from models.speakup import SpeakUp
from models.world_model import sample
from stage2.configs.schema import StageTwoConfig, TransitionConfig
from stage2.data.latents import LatentCacheDataset, stage2_controls
from stage2.evals.bootstrap import cluster_bootstrap
from stage2.models.real_turn import SteeringHead, TurnForecast, ViewRanker
from stage2.models.spatial import (
    CameraRotation,
    angular_distance,
    camera_angles,
    lift_residual,
    pool_grid,
    project_camera,
)
from stage2.models.transition import TransitionPredictor
from utils.hub import load_control_model, load_stage2_model

type Forecast = Callable[[SpeakUp, Tensor, Tensor, Tensor, int, int], Tensor]


def read_normalized_clips(
    dataset: LatentCacheDataset, indices: list[int], model: SpeakUp
) -> tuple[Tensor, Tensor, Tensor]:
    device = model.audio_mask.device
    video, audio, controls = (
        torch.stack([dataset.read_tensor(index, name) for index in indices]).to(device)
        for name in ("video", "audio", "actions")
    )
    video, audio = model.normalize(video, audio)
    settings = model.predictor.control_settings
    if settings is not None and settings.validity_flag:
        controls = stage2_controls(controls, settings.buttons + len(settings.axis_scales), True)
    return video, audio, controls


def flow_forecast(model: SpeakUp, video: Tensor, audio: Tensor, controls: Tensor, seed: int, steps: int) -> Tensor:
    context = model.context_steps
    noise = torch.Generator(device=video.device).manual_seed(seed)
    video_noise = torch.randn(video[:1, context:].shape, generator=noise, device=video.device)
    audio_noise = torch.randn(audio[:1, context:].shape, generator=noise, device=video.device)
    history = audio[:, :context] * model.audio_mask
    with torch.autocast(video.device.type, dtype=torch.bfloat16):
        return sample(
            model.predictor,
            video_noise.repeat(len(video), 1, 1, 1),
            audio_noise.repeat(len(video), 1, 1),
            video[:, :context],
            history,
            steps,
            model.objective_config.time_shift,
            target_controls=controls[:, context:],
            context_controls=controls[:, :context],
        )[0]


@jaxtyped(typechecker=beartype)
def paired_audio_forecasts(
    model: SpeakUp,
    video: Float[Tensor, "#candidate time patch video_feature"],
    audio: Float[Tensor, "#candidate time audio_feature"],
    controls: Shaped[Tensor, "candidate time action"],
    seed: int,
    steps: int,
    forecast: Forecast,
) -> tuple[
    Float[Tensor, "candidate future patch video_feature"], Float[Tensor, "candidate future patch video_feature"]
]:
    muted = audio.clone()
    muted[:, : model.context_steps] = 0
    candidate_count = controls.shape[0]
    video = video.expand(candidate_count, -1, -1, -1)
    stereo_forecast, muted_forecast = (
        forecast(model, video, hearing.expand(candidate_count, -1, -1), controls, seed, steps)
        for hearing in (audio, muted)
    )
    return stereo_forecast, muted_forecast


def pan_summary(
    case_scores: list[dict[str, object]], conditions: list[str], seed: int, draws: int
) -> dict[str, object]:
    room_interval, room_count = cluster_bootstrap([row["room"] for row in case_scores], seed, draws)
    observed = {
        mode: np.asarray([row["success"][mode] for row in case_scores], dtype=np.float64) for mode in conditions
    }
    offscreen = np.asarray([row["offscreen"] for row in case_scores], dtype=bool)
    comparisons = {}
    for mode in (
        "forecast_video",
        "forecast_muted_same_ranker",
        "muted_forecast_stereo_ranker",
        "direct_stereo",
        "warp_stereo",
    ):
        difference = observed["forecast_stereo"] - observed[mode]
        comparisons[mode] = {
            "success_gain": float(difference.mean()),
            "paired_room_interval": room_interval(difference),
        }
    errors = {}
    for mode in ("stereo", "video", "warp", "hold"):
        metrics = defaultdict(list)
        for row in case_scores:
            for name, value in row["latents"][mode].items():
                metrics[name].append(value)
        errors[mode] = {name: float(np.mean(values)) for name, values in metrics.items()}
    return {
        "cases": len(case_scores),
        "rooms": room_count,
        "offscreen": int(offscreen.sum()),
        "success": {
            mode: {
                "successes": int(scores.sum()),
                "reveals": int(scores[offscreen].sum()),
                "movements": sum(row["actions"][mode] != 1 for row in case_scores),
            }
            for mode, scores in observed.items()
        },
        "forecast_stereo_comparisons": comparisons,
        "latent_metrics": errors,
    }


class PanoramaScoring:
    def __init__(self, model: SpeakUp, fits: Path, rankers: Path, settings: StageTwoConfig) -> None:
        config = model.encoder_config
        self.device = model.audio_mask.device
        self.commands = torch.tensor(
            (-settings.data.evaluation_turn_degrees, 0, settings.data.evaluation_turn_degrees), device=self.device
        )
        self.tie_order = torch.tensor([1, 0, 2], device=self.device)
        self.move_penalty = settings.evaluation.move_cost * (self.commands != 0)
        audio_dim = config.audio_channels * config.audio_dimension
        width = settings.evaluation.fit_width
        self.rankers = {
            name: ViewRanker(config.video_dimension, audio_dim, width).to(self.device).eval()
            for name in ("stereo", "video")
        }
        for name, ranker in self.rankers.items():
            load_model(ranker, rankers / f"recorded_{name}.safetensors")
        self.direct = {
            name: SteeringHead(config.video_dimension, audio_dim, width).to(self.device).eval()
            for name in ("stereo", "video")
        }
        for name, weight in (("stereo", "stereo"), ("video", "muted")):
            load_model(self.direct[name], fits / f"{weight}.safetensors")
        side = config.image_size // 16
        self.geometry = TurnForecast(
            config.video_dimension, (side, side), settings.data.field_of_view_degrees, width
        ).to(self.device)
        # The independently fitted video controls expect features from a silent waveform.
        samples = (config.context_frames + 1) * (config.sample_rate // config.video_rate)
        silence = torch.zeros(1, 4, samples, device=self.device)
        silent_features = model.normalize_audio(model.encoder.encode_audio(silence))
        self.mute = silent_features[:, model.context_steps - config.video_rate : model.context_steps].mean(dim=1)

    def rank(self, opening: Tensor, pooled_candidates: Tensor, audio: Tensor, condition: str) -> int:
        logits = self.rankers[condition](opening, pooled_candidates, audio, self.commands)[0]
        scores = logits.sigmoid() - self.move_penalty
        return int(self.tie_order[scores[self.tie_order].argmax()])


@torch.inference_mode()
def evaluate_panorama(
    model: SpeakUp,
    dataset: LatentCacheDataset,
    scorer: PanoramaScoring,
    settings: StageTwoConfig,
    forecast: Forecast = flow_forecast,
    report_coverage: bool = False,
) -> dict[str, object]:
    reports = []
    boundary = model.context_steps
    endpoint_step = settings.data.turn_steps - 1
    for first in range(0, len(dataset), 3):
        indices = list(range(first, first + 3))
        video, audio, controls = read_normalized_clips(dataset, indices, model)
        seed = settings.fit.seed + first // 3
        stereo_future, muted_future = paired_audio_forecasts(
            model, video, audio, controls, seed, settings.evaluation.euler_steps, forecast
        )
        stereo, muted = stereo_future[:, endpoint_step], muted_future[:, endpoint_step]
        opening = video[:1, boundary - 1]
        pooled = opening.mean(dim=1)
        acoustic = (audio[:1, boundary - model.encoder_config.video_rate : boundary] * model.audio_mask).mean(dim=1)
        target = video[:, boundary + endpoint_step]
        warp = scorer.geometry.warp(opening, scorer.commands)[0]
        held = opening.expand_as(target)
        overlap = None
        if report_coverage:
            direction = camera_angles(controls[:, boundary : boundary + endpoint_step + 1])[:, -1:]
            projection = project_camera(held, direction, scorer.geometry.rays, scorer.geometry.extent)
            overlap = projection.overlap[:, 0, :, 0]
        stereo_views, muted_views, warped_views, recorded_views = (
            pool_grid(states[None], 2) for states in (stereo, muted, warp, target)
        )
        choices = {
            "forecast_stereo": scorer.rank(pooled, stereo_views, acoustic, "stereo"),
            "forecast_video": scorer.rank(pooled, muted_views, scorer.mute, "video"),
            "forecast_muted_same_ranker": scorer.rank(pooled, muted_views, scorer.mute, "stereo"),
            "muted_forecast_stereo_ranker": scorer.rank(pooled, muted_views, acoustic, "stereo"),
            "direct_stereo": int(scorer.direct["stereo"](pooled, acoustic).argmax()),
            "direct_video": int(scorer.direct["video"](pooled, scorer.mute).argmax()),
            "warp_stereo": scorer.rank(pooled, warped_views, acoustic, "stereo"),
            "recorded_stereo": scorer.rank(pooled, recorded_views, acoustic, "stereo"),
            "hold": 1,
        }
        source = dataset.read_tensor(first, "bearing")[0].to(video.device)
        visible = angular_distance(scorer.commands, source) <= settings.data.field_of_view_degrees / 2
        report = {
            "room": int(dataset.read_tensor(first, "group")[0]),
            "offscreen": bool(~visible[1]),
            "actions": choices,
            "success": {name: bool(visible[choice]) for name, choice in choices.items()},
            "latents": {},
        }
        for name, guess in (("stereo", stereo), ("video", muted), ("warp", warp), ("hold", held)):
            errors = (guess[:, None] - target[None]).abs().mean(dim=(2, 3))
            report["latents"][name] = {
                "endpoint_mae": float(errors.diagonal().mean()),
                "retrieval": float((errors.argmin(dim=1) == torch.arange(3, device=video.device)).float().mean()),
            }
            if overlap is not None:
                patch_error = (guess - target).abs().mean(dim=-1)
                for key, mask in (("overlap_mae", overlap), ("uncovered_mae", ~overlap)):
                    region = patch_error[mask]
                    if region.numel():
                        report["latents"][name][key] = float(region.mean())
        reports.append(report)
        if len(reports) % 20 == 0:
            print(f"Scored {len(reports)} of {len(dataset) // 3} panorama cases.", flush=True)
    return pan_summary(reports, list(choices), settings.fit.seed, settings.evaluation.bootstrap_draws)


@torch.inference_mode()
def evaluate_game(model: SpeakUp, dataset: LatentCacheDataset, settings: StageTwoConfig) -> dict[str, object]:
    boundary = model.context_steps
    reports = defaultdict(list)
    for index in range(len(dataset)):
        video, audio, controls = read_normalized_clips(dataset, [index], model)
        target = video[:, boundary:]
        seed = settings.fit.seed + index
        stereo, muted = paired_audio_forecasts(
            model, video, audio, controls, seed, settings.evaluation.euler_steps, flow_forecast
        )
        reverse = controls.clone()
        action_start = int(model.predictor.control_settings.validity_flag)
        reverse[:, boundary:, action_start:].neg_()
        other = flow_forecast(model, video, audio, reverse, seed, settings.evaluation.euler_steps)
        action = int(dataset.read_tensor(index, "action")[0])
        reports[action].append(
            {
                "stereo_mae": float((stereo - target).abs().mean()),
                "video_mae": float((muted - target).abs().mean()),
                "reverse_action_mae": float((other - target).abs().mean()),
                "hold_reference_mae": float((video[:, boundary - 1 : boundary] - target).abs().mean()),
            }
        )
    result = {}
    for action, rows in sorted(reports.items()):
        result[str(action)] = {
            "cases": len(rows),
            "mean": {name: float(np.mean([row[name] for row in rows])) for name in rows[0]},
            "stereo_beats_video": sum(row["stereo_mae"] < row["video_mae"] for row in rows),
            "correct_command_beats_reverse": sum(row["stereo_mae"] < row["reverse_action_mae"] for row in rows),
        }
    return result


@torch.inference_mode()
def evaluate_game_goals(
    model: SpeakUp, dataset: LatentCacheDataset, settings: StageTwoConfig, forecast: Forecast = flow_forecast
) -> dict[str, object]:
    boundary = model.context_steps
    margins: dict[str, list[float]] = {"stereo": [], "muted": []}
    for index in range(len(dataset)):
        video, audio, controls = read_normalized_clips(dataset, [index], model)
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
        stereo, muted = paired_audio_forecasts(
            model, video, audio, candidates, seed, settings.evaluation.euler_steps, forecast
        )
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


def evaluate_stage2(settings: StageTwoConfig, direct_fits: Path, rankers: Path, output: Path | None = None) -> None:
    fitted = settings.fit.output
    model = load_stage2_model(settings.fit.checkpoint, fitted).cuda()
    dataset = fitted.parent / "cache"
    with torch.inference_mode():
        scorer = PanoramaScoring(model, direct_fits, rankers, settings)
    results = {
        "seed": settings.fit.seed,
        "euler_steps": settings.evaluation.euler_steps,
        "panorama": evaluate_panorama(model, LatentCacheDataset(dataset / "panorama-test"), scorer, settings),
        "game": evaluate_game(model, LatentCacheDataset(dataset / "game-test"), settings),
    }
    if settings.data.source_clips is not None and "opencs2-test" in settings.data.source_clips:
        native = LatentCacheDataset(dataset / "opencs2-test")
        results["ordinary_gameplay"] = evaluate_game_goals(model, native, settings)
    write_report(results, output if output is not None else fitted / "held-out-results.json")


class TransitionForecast:
    def __init__(self, predictor: TransitionPredictor, grid: int, ears: int, geometry_only: bool = False) -> None:
        self.predictor, self.grid, self.ears = predictor, grid, ears
        self.geometry_only = geometry_only
        if geometry_only and predictor.camera is None:
            raise ValueError("A geometry baseline requires a configured camera projection.")

    def __call__(self, model: SpeakUp, video: Tensor, audio: Tensor, controls: Tensor, seed: int, steps: int) -> Tensor:
        context = model.context_steps
        history = video[:, :context]
        opening = history[:, -1:]
        side = isqrt(opening.shape[-2])
        actions = controls[:, context:]
        camera = self.predictor.camera
        if camera is not None:
            native = CameraRotation(side, camera.extent)(opening[:, 0], actions).patches
            if self.geometry_only:
                return native
        coarse_history = pool_grid(history, self.grid)
        with torch.autocast(video.device.type, dtype=torch.bfloat16):
            forecast = self.predictor.rollout(
                coarse_history,
                audio[:, :context, : self.ears],
                controls[:, :context],
                actions,
            )[0]
        if camera is not None:
            coarse_projection = camera(coarse_history[:, -1], actions).patches
            return native + lift_residual(forecast - coarse_projection, self.grid, side, "bilinear")
        residual = forecast - coarse_history[:, -1:]
        return opening + lift_residual(residual, self.grid, side, "nearest")


def load_transition(fit: Path, geometry_only: bool = False) -> tuple[TransitionConfig, SpeakUp, TransitionForecast]:
    settings = TransitionConfig.from_fit(fit)
    checkpoint = settings.fit.checkpoint
    original = PretrainConfig.from_checkpoint(checkpoint)
    model_config = original.model.model_copy(update={"recorded_controls": settings.fit.recorded_controls})
    base = load_control_model(checkpoint, original.model_copy(update={"model": model_config})).cuda().eval()
    ears = 2 * original.encoder.audio_dimension
    configuration = settings.transition.model
    predictor = TransitionPredictor.from_checkpoint(fit, settings, original.encoder, torch.device("cuda"))
    return settings, base, TransitionForecast(predictor, configuration.grid, ears, geometry_only)


def write_report(results: dict[str, object], output: Path) -> None:
    report = json.dumps(results, indent=2) + "\n"
    output.write_text(report)
    print(report, flush=True)


def counterstrike_results(
    latents: Path, model: SpeakUp, settings: TransitionConfig, forecast: TransitionForecast
) -> dict[str, object]:
    dataset = LatentCacheDataset(latents)
    result = evaluate_game_goals(model, dataset, settings, forecast)
    result["matches"] = len({int(dataset.read_tensor(row, "group")[0]) for row in range(len(dataset))})
    result["dataset"] = "CounterStrike-1K"
    return result


@torch.inference_mode()
def evaluate_heldout(
    fit: Path,
    cache: Path,
    direct: Path,
    rankers: Path,
    geometry_only: bool = False,
    counterstrike_latents: Path | None = None,
) -> None:
    settings, base, forecast = load_transition(fit, geometry_only)
    configuration = settings.transition.model
    panorama = evaluate_panorama(
        base,
        LatentCacheDataset(cache / "panorama-test"),
        PanoramaScoring(base, direct, rankers, settings),
        settings,
        forecast,
        report_coverage=configuration.camera is not None,
    )
    game = evaluate_game_goals(base, LatentCacheDataset(cache / "opencs2-test"), settings, forecast)
    results = {"chunk_frames": configuration.chunk, "panorama": panorama, "ordinary_gameplay": game}
    filename = "geometry-held-out-results.json" if geometry_only else "held-out-results.json"
    write_report(results, fit / filename)
    if counterstrike_latents is not None:
        filename = "geometry-counterstrike1k-results.json" if geometry_only else "counterstrike1k-results.json"
        write_report(counterstrike_results(counterstrike_latents, base, settings, forecast), fit / filename)


def command_line() -> None:
    parser = argparse.ArgumentParser(description="Evaluate action-conditioned latent transitions.")
    datasets = parser.add_subparsers(dest="dataset", required=True)
    stage2 = datasets.add_parser("stage2", help="Score the action-conditioned Stage 2 world model.")
    heldout = datasets.add_parser("heldout", help="Score panoramas and OpenCS2.")
    counterstrike = datasets.add_parser("counterstrike1k", help="Score CounterStrike-1K.")
    stage2.add_argument("config", type=Path)
    stage2.add_argument("direct_fits", type=Path)
    stage2.add_argument("rankers", type=Path)
    stage2.add_argument("overrides", nargs="*")
    stage2.add_argument("--output", type=Path)
    for command in (heldout, counterstrike):
        command.add_argument("fit", type=Path)
        command.add_argument("--geometry-only", action="store_true")
    heldout.add_argument("cache", type=Path)
    heldout.add_argument("direct", type=Path)
    heldout.add_argument("rankers", type=Path)
    heldout.add_argument(
        "--counterstrike-latents", type=Path, help="Also score CounterStrike-1K with the loaded model."
    )
    counterstrike.add_argument("latents", type=Path)
    counterstrike.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.dataset == "stage2":
        settings = StageTwoConfig.model_validate(load_run_settings(args.config, args.overrides))
        evaluate_stage2(settings, args.direct_fits, args.rankers, args.output)
    elif args.dataset == "heldout":
        evaluate_heldout(
            args.fit, args.cache, args.direct, args.rankers, args.geometry_only, args.counterstrike_latents
        )
    else:
        with torch.inference_mode():
            settings, model, forecast = load_transition(args.fit, args.geometry_only)
            write_report(counterstrike_results(args.latents, model, settings, forecast), args.output)


if __name__ == "__main__":
    command_line()
