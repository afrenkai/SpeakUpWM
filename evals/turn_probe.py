import argparse
import json
import math
from pathlib import Path
import torch
from beartype import beartype
from einops import rearrange, reduce
from jaxtyping import Float, jaxtyped
from safetensors import safe_open
from torch import Tensor
from data.control_types import ControlLayout
from evals.direction_probe import auc, bootstrap, fit_probe


@jaxtyped(typechecker=beartype)
def pair_features(
    start_frame: Float[Tensor, "clip patch feature"], end_frame: Float[Tensor, "clip patch feature"], max_shift: int
) -> dict[str, Tensor]:
    grid = math.isqrt(start_frame.shape[1])
    start, end = (
        torch.nn.functional.normalize(
            reduce(frame, "clip (row column) feature -> clip column feature", "mean", row=grid), dim=-1
        )
        for frame in (start_frame, end_frame)
    )
    correlations = []
    for shift in range(-max_shift, max_shift + 1):
        low, high = max(0, shift), grid + min(0, shift)
        overlap = (start[:, low:high] * end[:, low - shift : high - shift]).sum(dim=-1)
        correlations.append(overlap.mean(dim=-1))
    start_pooled = reduce(start_frame, "clip patch feature -> clip feature", "mean")
    end_pooled = reduce(end_frame, "clip patch feature -> clip feature", "mean")
    return {
        "pooled_pair": torch.cat((start_pooled, end_pooled), dim=-1),
        "pooled_difference": end_pooled - start_pooled,
        "column_difference": rearrange(end - start, "clip column feature -> clip (column feature)"),
        "shift_correlation": torch.stack(correlations, dim=-1),
    }


def turn_features(
    directory: Path, anchor: int, horizons: list[int], max_shift: int, mouse_index: int, degrees_per_count: float
) -> dict[str, Tensor]:
    steps = [anchor, *[anchor + horizon for horizon in horizons]]
    rows: dict[str, list[Tensor]] = {}
    for shard in sorted(directory.glob("shard_*.safetensors")):
        with safe_open(str(shard), "pt") as handle:
            video = handle.get_slice("video")[:, steps].float()
            mouse = handle.get_slice("actions")[:, :, mouse_index].float()
        for position, horizon in enumerate(horizons, start=1):
            parts = {
                f"h{horizon}/{kind}": value
                for kind, value in pair_features(video[:, 0], video[:, position], max_shift).items()
            }
            parts[f"h{horizon}/degrees"] = -mouse[:, anchor + 1 : anchor + horizon + 1].sum(dim=-1) * degrees_per_count
            for name, value in parts.items():
                rows.setdefault(name, []).append(value)
    return {name: torch.cat(values) for name, values in rows.items()}


def main(
    train: Path,
    tests: list[Path],
    anchor: int,
    horizons: list[int],
    max_shift: int,
    minimum_degrees: float,
    output: Path,
) -> None:
    layout = ControlLayout()
    mouse_index = layout.keyboard_count + len(layout.mouse_buttons)
    settings = (anchor, horizons, max_shift, mouse_index, 0.022)
    train_features = turn_features(train, *settings)
    test_features = {test: turn_features(test, *settings) for test in tests}
    results: dict[str, dict[str, object]] = {}
    for horizon in horizons:
        degrees = train_features[f"h{horizon}/degrees"]
        kept = degrees.abs() >= minimum_degrees
        labels = (degrees[kept] > 0).float()
        for kind in ("pooled_pair", "pooled_difference", "column_difference", "shift_correlation"):
            name = f"h{horizon}/{kind}"
            weights, bias = fit_probe(train_features[name][kept], labels, 1e-3, 200)
            for test in tests:
                test_degrees = test_features[test][f"h{horizon}/degrees"]
                present = test_degrees.abs() >= minimum_degrees
                test_labels = (test_degrees[present] > 0).float()
                scores = test_features[test][name][present] @ weights + bias
                accuracy = float(((scores > 0).float() == test_labels).float().mean())
                low, high, area_low, area_high = bootstrap(scores, test_labels, 500)
                key = f"{name}/{test.name}"
                results[key] = {
                    "accuracy": accuracy,
                    "accuracy_ci": [low, high],
                    "auc": auc(scores, test_labels),
                    "auc_ci": [area_low, area_high],
                    "majority": float(max(test_labels.mean(), 1 - test_labels.mean())),
                    "clips": test_labels.numel(),
                    "train_clips": int(kept.sum()),
                }
                print(
                    f"{key:48s} n {test_labels.numel():4d} acc {accuracy:.3f} [{low:.3f},{high:.3f}] "
                    f"auc {results[key]['auc']:.3f} [{area_low:.3f},{area_high:.3f}]",
                    flush=True,
                )
    output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("train", type=Path)
    parser.add_argument("tests", type=Path, nargs="+")
    parser.add_argument("--anchor", type=int, default=35)
    parser.add_argument("--horizons", type=int, nargs="+", default=[4, 12, 28])
    parser.add_argument("--max-shift", type=int, default=6)
    parser.add_argument("--minimum-degrees", type=float, default=15.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.train, args.tests, args.anchor, args.horizons, args.max_shift, args.minimum_degrees, args.output)
