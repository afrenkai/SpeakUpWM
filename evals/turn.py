import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from einops import rearrange, reduce
from scipy.stats import bootstrap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import Tensor
from torch.utils.data import Dataset
from configs.loading import load_run_settings
from configs.schema import PretrainConfig, TurnConfig
from data.latents import LatentCacheDataset, open_event_source
from models.speakup import SpeakUp
from utils.hub import SpeakUpModel


def pair_features(start_frame: Tensor, end_frame: Tensor, max_shift: int) -> dict[str, Tensor]:
    """Describe a pair of video frames for a horizontal turn probe.

    Pass tensors with shape (clip, patch, feature) and a square patch grid.
    Use a maximum shift smaller than the number of grid columns.
    """
    grid = math.isqrt(start_frame.shape[1])
    start, end = (
        torch.nn.functional.normalize(
            reduce(frame, "clip (row column) feature -> clip column feature", "mean", row=grid), dim=-1
        )
        for frame in (start_frame, end_frame)
    )
    # Compare only columns that overlap after the shift. Each column vector has unit norm when nonzero.
    correlations = [
        (start[:, max(0, shift) : grid + min(0, shift)] * end[:, max(0, -shift) : grid + min(0, -shift)])
        .sum(-1)
        .mean(-1)
        for shift in range(-max_shift, max_shift + 1)
    ]
    start_pooled, end_pooled = start_frame.mean(dim=1), end_frame.mean(dim=1)
    return {
        "pooled_pair": torch.cat((start_pooled, end_pooled), dim=-1),
        "column_difference": rearrange(end - start, "clip column feature -> clip (column feature)"),
        "shift_correlation": torch.stack(correlations, dim=-1),
    }


@torch.no_grad()
def clip_scores(
    model: SpeakUp,
    dataset: Dataset,
    swapped: Dataset | None,
    variant: str,
    probes: dict[str, Pipeline],
    settings: TurnConfig,
) -> dict[str, np.ndarray]:
    """Score recorded and sampled futures with each fitted turn probe.

    Return one score per clip and average the probe scores across sampled futures.
    Reuse the initial noise for each clip across audio variants.
    """
    device, context = model.audio_mask.device, model.context_steps
    normalizer = model.normalizer.video
    rows: dict[str, list[float]] = {}
    for index in range(len(dataset)):
        clip = dataset[index]
        video, audio = model.normalize(clip["video"][None].to(device), clip["audio"][None].to(device))
        match variant:
            case "muted":
                # Zero the normalized context audio.
                audio[:, :context] = 0.0
            case "swapped":
                audio[:, :context] = model.normalize(video, swapped[index]["audio"][None].to(device))[1][:, :context]
        predicted = model.generate(
            video[:, :context], audio[:, :context], settings.futures, settings.steps, settings.seed + index
        )[0][0]
        futures = predicted.float() * normalizer.standard_deviation + normalizer.mean
        real = clip["video"].to(device).float()
        start = real[context - 1]
        for horizon in settings.horizons:
            predicted_pairs = pair_features(
                start.expand_as(futures[:, horizon - 1]), futures[:, horizon - 1], settings.max_shift
            )
            real_pairs = pair_features(start[None], real[context - 1 + horizon][None], settings.max_shift)
            for kind in settings.kinds:
                probe = probes[f"h{horizon}/{kind}"]
                rows.setdefault(f"h{horizon}/{kind}/predicted", []).append(
                    float(probe.decision_function(predicted_pairs[kind].cpu().numpy()).mean())
                )
                rows.setdefault(f"h{horizon}/{kind}/real", []).append(
                    float(probe.decision_function(real_pairs[kind].cpu().numpy())[0])
                )
    return {name: np.array(values) for name, values in rows.items()}


def main(
    repository: str, config: Path, output: Path, train_caches: list[Path], sources: list[Path], settings: TurnConfig
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = PretrainConfig.model_validate(load_run_settings(config, [])).data
    model = SpeakUpModel.from_pretrained(repository).speakup.to(device)
    anchor = model.context_steps - 1
    rows: dict[str, list[Tensor]] = {}
    for cache in train_caches:
        dataset = LatentCacheDataset(cache)
        clips = [dataset[index] for index in range(len(dataset))]
        video = torch.stack([clip["video"] for clip in clips]).float()
        actions = torch.stack([clip["actions"] for clip in clips]).float()
        for horizon in settings.horizons:
            features = pair_features(video[:, anchor], video[:, anchor + horizon], settings.max_shift)
            for kind, value in features.items():
                rows.setdefault(f"h{horizon}/{kind}", []).append(value)
            degrees = (
                -actions[:, anchor + 1 : anchor + horizon + 1, settings.mouse_axis].sum(dim=-1)
                * settings.degrees_per_count
            )
            rows.setdefault(f"h{horizon}/degrees", []).append(degrees)
    features = {name: torch.cat(values).numpy() for name, values in rows.items()}
    probes = {}
    for horizon in settings.horizons:
        degrees = features[f"h{horizon}/degrees"]
        kept = np.abs(degrees) >= settings.minimum_degrees
        # Convert the weight decay for a mean loss to the inverse penalty used by the probe.
        regularization = 1.0 / (2 * settings.probe_weight_decay * kept.sum())
        for kind in settings.kinds:
            probe = make_pipeline(
                StandardScaler(), LogisticRegression(C=regularization, max_iter=settings.probe_iterations)
            )
            probes[f"h{horizon}/{kind}"] = probe.fit(features[f"h{horizon}/{kind}"][kept], degrees[kept] > 0)
    summary: dict[str, object] = {}
    for source in sources:
        name, dataset, swapped, table = open_event_source(source, data, model.encoder)
        turn = table.reaction_turn_degrees.to_numpy()
        kept = np.abs(turn) >= settings.minimum_degrees
        labels = {"turn": turn[kept] > 0, "enemy_side": table.context_yaw_error.to_numpy()[kept] > 0}
        scores = {
            variant: clip_scores(model, dataset, swapped, variant, probes, settings) for variant in settings.variants
        }
        for variant, values in scores.items():
            for key, value in values.items():
                if key.endswith("/real") and variant != "true":
                    continue
                for target, label in labels.items():
                    described = {}
                    for statistic_name, statistic in (
                        ("accuracy", lambda score, truth: ((score > 0) == truth).mean()),
                        ("auc", lambda score, truth: roc_auc_score(truth, score)),
                    ):
                        interval = bootstrap(
                            (value[kept], label),
                            statistic,
                            paired=True,
                            vectorized=False,
                            n_resamples=settings.bootstrap_draws,
                            method="percentile",
                            random_state=0,
                        ).confidence_interval
                        described[statistic_name] = float(statistic(value[kept], label))
                        described[f"{statistic_name}_ci"] = [interval.low, interval.high]
                    summary[f"{name}/{variant}/{key}/{target}"] = described
                if variant != "true" and key.endswith("/predicted"):
                    original = scores["true"][key][kept]
                    summary[f"{name}/{variant}/{key}/flipped"] = float(((original > 0) != (value[kept] > 0)).mean())
    output.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="afrenkai/speakup")
    parser.add_argument("--train-caches", type=Path, nargs="+", required=True)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    main(args.model, args.config, args.output, args.train_caches, args.sources, TurnConfig())
