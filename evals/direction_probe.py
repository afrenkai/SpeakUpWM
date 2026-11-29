import argparse
import json
from pathlib import Path
import pandas
import torch
from einops import rearrange
from safetensors import safe_open
from torch import Tensor


def window_features(
    directory: Path, context_steps: int, channels: int, phases: int, stereo_features: int, field_features: int
) -> dict[str, Tensor]:
    rows: dict[str, list[Tensor]] = {}
    for shard in sorted(directory.glob("shard_*.safetensors")):
        with safe_open(str(shard), "pt") as handle:
            audio = handle.get_slice("audio")[:, :context_steps].float()
            video = handle.get_slice("video")[:, context_steps - 4 : context_steps].float()
        layout = rearrange(audio, "clip time (channel rest) -> clip time channel rest", channel=channels)
        recent = layout[:, -10:].mean(dim=1)
        spatial = rearrange(recent[:, 2], "clip (phase feature) -> clip phase feature", phase=phases).mean(dim=1)
        parts = {
            "audio_all": recent.flatten(1),
            "audio_semantic": recent[:, :2].flatten(1),
            "audio_left_minus_right": recent[:, 0] - recent[:, 1],
            "audio_spatial": recent[:, 2:].flatten(1),
            "audio_stereo_cues": spatial[:, :stereo_features],
            "audio_sound_field": spatial[:, stereo_features:field_features],
            "video_recent": rearrange(video, "clip time patch feature -> clip (time feature) patch").mean(dim=-1),
        }
        for name, value in parts.items():
            rows.setdefault(name, []).append(value)
    return {name: torch.cat(values) for name, values in rows.items()}


def fit_probe(features: Tensor, labels: Tensor, weight_decay: float, steps: int) -> tuple[Tensor, Tensor]:
    mean, scale = features.mean(dim=0), features.std(dim=0).clamp_min(1e-4)
    normalized = (features - mean) / scale
    weights = torch.zeros(features.shape[1], requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights, bias], max_iter=steps, line_search_fn="strong_wolfe")

    def closure() -> Tensor:
        optimizer.zero_grad()
        logits = normalized @ weights + bias
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(logits, labels) + weight_decay * weights.square().sum()
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    return weights.detach() / scale, bias.detach() - (mean / scale) @ weights.detach()


def auc(scores: Tensor, labels: Tensor) -> float:
    order = scores.argsort()
    ranks = torch.empty_like(scores)
    ranks[order] = torch.arange(1, scores.numel() + 1, dtype=scores.dtype)
    positives = labels.sum()
    negatives = labels.numel() - positives
    return float((ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def bootstrap(scores: Tensor, labels: Tensor, draws: int) -> tuple[float, float, float, float]:
    generator = torch.Generator().manual_seed(0)
    accuracies, areas = [], []
    for draw in range(draws):
        index = torch.randint(labels.numel(), (labels.numel(),), generator=generator)
        accuracies.append(float(((scores[index] > 0).float() == labels[index]).float().mean()))
        areas.append(auc(scores[index], labels[index]))
    accuracy, area = torch.tensor(accuracies), torch.tensor(areas)
    return (
        float(accuracy.quantile(0.025)),
        float(accuracy.quantile(0.975)),
        float(area.quantile(0.025)),
        float(area.quantile(0.975)),
    )


def labels_for(directory: Path, target: str, max_diffuseness: float, visual_quantile: float) -> Tensor:
    windows = pandas.read_parquet(directory / "windows.parquet")
    match target:
        case "left":
            label, valid = windows.context_yaw_error > 0, windows.context_yaw_error.notna()
        case "behind":
            label, valid = windows.context_yaw_error.abs() > 120, windows.context_yaw_error.notna()
        case "gunshot":
            label, valid = windows.cue == "gunshot", windows.cue.notna()
        case "audio_left" | "audio_behind" | "audio_up":
            label = {
                "audio_left": windows.audio_azimuth > 0,
                "audio_behind": windows.audio_azimuth.abs() > 90,
                "audio_up": windows.audio_elevation > 0,
            }[target]
            valid = windows.audio_diffuseness < max_diffuseness
            if target == "audio_up":
                valid = valid & windows.audio_has_elevation
        case "visual_left" | "visual_behind" | "visual_up":
            label = {
                "visual_left": windows.visual_azimuth > 0,
                "visual_behind": windows.visual_azimuth.abs() > 90,
                "visual_up": windows.visual_elevation > 0,
            }[target]
            valid = windows.visual_peak >= windows.visual_peak.quantile(visual_quantile)
    values = torch.tensor(label.to_numpy(), dtype=torch.float32)
    return torch.where(torch.tensor(valid.to_numpy(), dtype=torch.bool), values, torch.nan)


def main(
    train: Path,
    tests: list[Path],
    targets: list[str],
    feature_settings: tuple[int, int, int, int, int],
    max_diffuseness: float,
    visual_quantile: float,
    output: Path,
) -> None:
    train_features = window_features(train, *feature_settings)
    test_features = {test: window_features(test, *feature_settings) for test in tests}
    results: dict[str, dict[str, object]] = {}
    for target in targets:
        train_labels = labels_for(train, target, max_diffuseness, visual_quantile)
        kept = ~train_labels.isnan()
        for name, features in train_features.items():
            if features[kept].std(dim=0).max() == 0:
                continue
            weights, bias = fit_probe(features[kept], train_labels[kept], 1e-3, 200)
            for test in tests:
                test_labels = labels_for(test, target, max_diffuseness, visual_quantile)
                present = ~test_labels.isnan()
                test_labels = test_labels[present]
                if test_labels.sum() in (0, test_labels.numel()):
                    continue
                scores = test_features[test][name][present] @ weights + bias
                accuracy = float(((scores > 0).float() == test_labels).float().mean())
                low, high, area_low, area_high = bootstrap(scores, test_labels, 500)
                majority = float(max(test_labels.mean(), 1 - test_labels.mean()))
                key = f"{target}/{name}/{test.parent.name}/{test.name}"
                results[key] = {
                    "accuracy": accuracy,
                    "accuracy_ci": [low, high],
                    "auc": auc(scores, test_labels),
                    "auc_ci": [area_low, area_high],
                    "majority": majority,
                    "clips": test_labels.numel(),
                    "train_clips": int(kept.sum()),
                }
                print(
                    f"{key:72s} n {test_labels.numel():4d} acc {accuracy:.3f} [{low:.3f},{high:.3f}] "
                    f"auc {results[key]['auc']:.3f} [{area_low:.3f},{area_high:.3f}] majority {majority:.3f}",
                    flush=True,
                )
    output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("train", type=Path)
    parser.add_argument("tests", type=Path, nargs="+")
    parser.add_argument("--targets", nargs="+", default=["left", "behind", "gunshot"])
    parser.add_argument("--context-steps", type=int, default=36)
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--phases", type=int, default=5)
    parser.add_argument("--stereo-features", type=int, default=161)
    parser.add_argument("--field-features", type=int, default=419)
    parser.add_argument("--max-diffuseness", type=float, default=0.5)
    parser.add_argument("--visual-quantile", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(
        args.train,
        args.tests,
        args.targets,
        (args.context_steps, args.channels, args.phases, args.stereo_features, args.field_features),
        args.max_diffuseness,
        args.visual_quantile,
        args.output,
    )
