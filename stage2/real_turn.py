import argparse
import json
from math import isqrt
from pathlib import Path
import numpy as np
import torch
from numpy.typing import NDArray
from safetensors.torch import load_file, save_model
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import Tensor
from torch.nn import functional
from configs.loading import load_run_settings
from stage2.configs.schema import RecordedTurnConfig
from stage2.data.panoramic_turn import TurnWindow, angle
from stage2.evals.bootstrap import cluster_bootstrap
from stage2.models.real_turn import SteeringHead, TurnForecast


def read_rows(cache: Path, source: str, split: str) -> list[TurnWindow]:
    return [TurnWindow(**row) for row in json.loads((cache / f"{source}-{split}.json").read_text())]


def read_data(cache: Path, source: str, split: str) -> dict[str, Tensor]:
    return load_file(cache / f"{source}-{split}.safetensors")


def angles(rows: list[TurnWindow]) -> NDArray[np.float64]:
    relative = []
    for row in rows:
        if row.source is None:
            raise ValueError("Direction scoring requires an annotated source.")
        relative.append(angle(row.source - row.heading))
    return np.asarray(relative, dtype=np.float64)


def controls(settings: RecordedTurnConfig, device: torch.device) -> Tensor:
    return torch.tensor((-settings.turn_degrees, 0.0, settings.turn_degrees), device=device)


@torch.no_grad()
def predict_steering(
    model: SteeringHead,
    data: dict[str, Tensor],
    mode: int,
    audio_only: bool,
    settings: RecordedTurnConfig,
    device: torch.device,
) -> Tensor:
    results = []
    for start in range(0, len(data["video"]), settings.batch_size):
        batch = slice(start, start + settings.batch_size)
        vision = data["video"][batch, 0].to(device).float().mean(dim=1)
        if audio_only:
            vision = torch.zeros_like(vision)
        results.append(model(vision, data["audio"][batch, mode].to(device).float()).cpu())
    return torch.cat(results)


def fit_steering(
    training: dict[str, Tensor],
    validation: dict[str, Tensor],
    labels: Tensor,
    targets: Tensor,
    mode: int,
    audio_only: bool,
    settings: RecordedTurnConfig,
    device: torch.device,
) -> tuple[SteeringHead, list[float]]:
    torch.manual_seed(settings.seed)
    shuffle = torch.Generator().manual_seed(settings.seed)
    model = SteeringHead(training["video"].shape[-1], training["audio"].shape[-1], settings.fit_width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    curve: list[float] = []
    best = float("inf")
    saved: dict[str, Tensor] = {}
    for epoch in range(settings.epochs):
        model.train()
        for rows in torch.randperm(len(labels), generator=shuffle).split(settings.batch_size):
            video = training["video"][rows, 0].to(device).float().mean(dim=1)
            audio = training["audio"][rows, mode].to(device).float()
            if audio_only:
                video = torch.zeros_like(video)
            optimizer.zero_grad(set_to_none=True)
            loss = functional.cross_entropy(model(video, audio), labels[rows].to(device))
            loss.backward()
            optimizer.step()
        prediction = predict_steering(model.eval(), validation, mode, audio_only, settings, device)
        metric = functional.cross_entropy(prediction, targets).item()
        curve.append(metric)
        if metric < best:
            best, peak = metric, epoch
            saved = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if epoch - peak >= settings.patience:
            break
    model.load_state_dict(saved)
    return model.eval(), curve


def report_steering(
    choices: dict[str, NDArray[np.intp]],
    rows: list[TurnWindow],
    settings: RecordedTurnConfig,
) -> dict[str, object]:
    relative = angles(rows)
    actions = controls(settings, torch.device("cpu")).numpy()
    target = abs(relative[:, None] - actions).argmin(axis=1)
    commands = np.asarray((-settings.turn_degrees, 0.0, settings.turn_degrees))
    offscreen = abs(relative) > settings.field_of_view / 2
    runs = {}
    scores = {}
    represented_actions = np.unique(target)
    for mode, chosen in choices.items():
        error = (relative - commands[chosen] + 180) % 360 - 180
        executed = abs(error) <= settings.field_of_view / 2
        scores[mode] = executed.astype(float)
        runs[mode] = {
            "action_accuracy": float((chosen == target).mean()),
            "balanced_action_accuracy": float(
                np.mean([(chosen[target == action] == action).mean() for action in represented_actions])
            ),
            "success": float(executed.mean()),
            "successes": int(executed.sum()),
            "cases": len(rows),
            "offscreen_successes": int((executed & offscreen).sum()),
            "utility": float((scores[mode] - settings.move_cost * (chosen != 1)).mean()),
        }
    by_recording, recordings = cluster_bootstrap(
        [row.recording for row in rows], settings.seed, settings.bootstrap_draws
    )
    by_room, rooms = cluster_bootstrap([row.group for row in rows], settings.seed, settings.bootstrap_draws)
    recording_comparisons, room_comparisons = {}, {}
    for reference in (name for name in scores if name != "stereo"):
        delta = scores["stereo"] - scores[reference]
        name, gain = f"stereo_vs_{reference}", float(delta.mean())
        recording_comparisons[name] = {"gain": gain, "paired_95_ci": by_recording(delta)}
        room_comparisons[name] = {"gain": gain, "paired_95_ci": by_room(delta)}
    return {
        "steering": {
            "recordings": recordings,
            "bootstrap_unit": "recording",
            "bootstrap_groups": recordings,
            "target_counts_left_hold_right": np.bincount(target, minlength=3).tolist(),
            "offscreen_cases": int(offscreen.sum()),
            "policies": runs,
            "paired": recording_comparisons,
        },
        "steering_room_intervals": room_comparisons,
        "test_rooms": rooms,
    }


@torch.no_grad()
def forecast_scores(
    model: TurnForecast, video: Tensor, settings: RecordedTurnConfig, device: torch.device
) -> dict[str, dict[str, float]]:
    command = controls(settings, device)
    errors: dict[str, list[Tensor]] = {"fit": [], "warp": [], "hold": []}
    correct: dict[str, list[Tensor]] = {"fit": [], "warp": [], "hold": []}
    for batch in video.split(settings.batch_size):
        views = batch.to(device).float()
        opening, actual = views[:, 0], views[:, 1:]
        for label, prediction in (
            ("fit", model(opening, command)),
            ("warp", model.warp(opening, command)),
            ("hold", opening[:, None].expand_as(actual)),
        ):
            distance = (prediction[:, :, None] - actual[:, None]).abs().mean(dim=(-2, -1))
            errors[label].append(distance.diagonal(dim1=1, dim2=2).cpu())
            correct[label].append((distance.argmin(dim=-1) == torch.arange(len(command), device=device)).cpu())
    return {
        name: {
            "video_mae": torch.cat(errors[name]).mean().item(),
            "action_retrieval": torch.cat(correct[name]).float().mean().item(),
        }
        for name in errors
    }


def fit_forecast(
    training: Tensor,
    validation: dict[str, Tensor],
    settings: RecordedTurnConfig,
    device: torch.device,
) -> tuple[TurnForecast, list[float]]:
    torch.manual_seed(settings.seed)
    shuffle = torch.Generator().manual_seed(settings.seed)
    side = isqrt(training.shape[-2])
    model = TurnForecast(training.shape[-1], (side, side), settings.field_of_view, settings.fit_width).to(device)
    command = controls(settings, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    best = float("inf")
    saved: dict[str, Tensor] = {}
    curve = []
    for epoch in range(settings.epochs):
        for rows in torch.randperm(len(training), generator=shuffle).split(settings.batch_size):
            views = training[rows].to(device).float()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                proposal = model(views[:, 0], command)
                loss = (proposal.float() - views[:, 1:]).abs().mean()
            loss.backward()
            optimizer.step()
        metric = float(
            np.mean(
                [
                    forecast_scores(model.eval(), video, settings, device)["fit"]["video_mae"]
                    for video in validation.values()
                ]
            )
        )
        curve.append(metric)
        if metric < best:
            best, peak = metric, epoch
            saved = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if (epoch + 1) % 5 == 0:
            print(f"Forecast fit epoch {epoch + 1}, validation MAE {metric:.3f}", flush=True)
        if epoch - peak >= settings.patience:
            break
    model.load_state_dict(saved)
    return model.eval(), curve


def run(cache: Path, output: Path, settings: RecordedTurnConfig) -> None:
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    starss_training = read_data(cache, "starss23", "train")
    starss_val = read_data(cache, "starss23", "validation")
    command = controls(settings, torch.device("cpu")).numpy()
    train = read_rows(cache, "starss23", "train")
    val = read_rows(cache, "starss23", "validation")
    labels = torch.from_numpy(abs(angles(train)[:, None] - command).argmin(axis=1))
    targets = torch.from_numpy(abs(angles(val)[:, None] - command).argmin(axis=1))
    heads, curves = {}, {}
    for name, mode, acoustic in (
        ("stereo", 0, False),
        ("mono", 1, False),
        ("muted", 2, False),
        ("audio_only", 0, True),
    ):
        model, curves[name] = fit_steering(
            starss_training, starss_val, labels, targets, mode, acoustic, settings, device
        )
        heads[name] = model
        save_model(model, output / f"{name}.safetensors")
    waveform = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(
        starss_training["waveform"], labels
    )
    sphere = read_data(cache, "sphere360", "train")["video"]
    forecast, curve = fit_forecast(
        torch.cat((starss_training["video"], sphere)),
        {"starss23": starss_val["video"], "sphere360": read_data(cache, "sphere360", "validation")["video"]},
        settings,
        device,
    )
    save_model(forecast, output / "yaw-forecast.safetensors")
    # The fixed test labels first enter after both model selections and checkpoint saves.
    test = read_data(cache, "starss23", "test")
    rows = read_rows(cache, "starss23", "test")
    choices = {
        name: predict_steering(heads[head], test, mode, audio_only, settings, device).numpy().argmax(axis=1)
        for name, head, mode, audio_only in (
            ("stereo", "stereo", 0, False),
            ("mono", "mono", 1, False),
            ("muted", "muted", 2, False),
            ("audio_only", "audio_only", 0, True),
            ("swapped", "stereo", 3, False),
        )
    }
    choices["waveform"] = waveform.predict(test["waveform"])
    choices["hold"] = np.full(len(rows), 1, dtype=np.intp)
    result = {
        "settings": settings.model_dump(),
        **report_steering(choices, rows, settings),
        "forecast": {
            "starss23": forecast_scores(forecast, test["video"], settings, device),
            "sphere360": forecast_scores(forecast, read_data(cache, "sphere360", "test")["video"], settings, device),
        },
        "validation_curve": {"steering": curves, "forecast": curve},
        "counts": {
            "starss23": {"train": len(train), "validation": len(val), "test": len(rows)},
            "sphere360": {
                split: len(read_rows(cache, "sphere360", split)) for split in ("train", "validation", "test")
            },
        },
    }
    np.savez_compressed(output / "decisions.npz", **choices)
    report = json.dumps(result, indent=2)
    (output / "scores.json").write_text(report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    settings = RecordedTurnConfig.model_validate(load_run_settings(args.config, []))
    run(args.cache, args.output, settings)
