import argparse
import json
from itertools import groupby
from operator import itemgetter
from pathlib import Path
import numpy as np
from stage2.configs.policy import NavigationTrainingReport
from stage2.data.omniecho_nav import load_episodes, policy_episodes
from stage2.data.omniecho_nav_types import NavigationRun
from stage2.evals.bootstrap import resample_indices


def load_policy_results(root: Path, arms: tuple[str, ...]) -> dict[str, NavigationRun]:
    results: dict[str, NavigationRun] = {}
    for arm in arms:
        results.update(json.loads((root / arm / "test.json").read_text()))
    return results


def run(data: Path, root: Path, seed: int, draws: int) -> None:
    splits = policy_episodes(load_episodes(data), seed)
    expected = {(scene.stem, episode.episode_id) for scene, episodes in splits["test"].items() for episode in episodes}
    arms = ("speakup_stereo", "speakup_video", "vjepa21_b")
    results = load_policy_results(root, arms)
    training = {}
    for arm in arms:
        report = NavigationTrainingReport.model_validate_json((root / arm / "training.json").read_text())
        training[arm] = {
            "policy_parameters": report.policy_parameters,
            "train_trajectories": report.train_trajectories,
            "train_actions": report.train_actions,
            "validation_trajectories": report.validation_trajectories,
            "best_epoch": report.best_epoch,
        }
    if len({values["policy_parameters"] for values in training.values()}) != 1:
        raise ValueError("The matched policies must have the same capacity.")
    trials = {}
    for arm, values in results.items():
        rows = values["trials"]
        indexed = {(row["scene"], row["episode"]): row for row in rows}
        if len(rows) != len(indexed) or indexed.keys() != expected:
            raise ValueError(f"{arm} does not cover the complete held-out episode split exactly once.")
        trials[arm] = indexed
    grouped = [list(keys) for scene, keys in groupby(sorted(expected), key=itemgetter(0))]
    samples = resample_indices(len(grouped), seed, draws)
    episode_counts = [len(keys) for keys in grouped]
    comparisons = {}
    for arm in ("speakup_video", "vjepa21_b", "straight_oracle_stop"):
        scores = {}
        for name in ("success", "spl"):
            differences = np.array(
                [
                    np.mean(
                        [float(trials["speakup_stereo"][key][name]) - float(trials[arm][key][name]) for key in keys]
                    )
                    for keys in grouped
                ]
            )
            scores[name] = {
                "episode_weighted_gain": float(np.average(differences, weights=episode_counts)),
                "scene_mean_gain": float(differences.mean()),
                "paired_scene_bootstrap_95_percent": np.quantile(
                    differences[samples].mean(axis=1), [0.025, 0.975]
                ).tolist(),
            }
        comparisons[arm] = scores
    report = {
        "dataset": "PKU-VaLuE-Lab/OmniEchoBench",
        "seed": seed,
        "splits": {
            split: {"scenes": len(scenes), "episodes": sum(len(episodes) for episodes in scenes.values())}
            for split, scenes in splits.items()
        },
        "training": training,
        "closed_loop": {
            arm: {name: result[name] for name in ("episodes", "scenes", "success", "spl")}
            for arm, result in results.items()
        },
        "stereo_minus_control": comparisons,
    }
    report_text = json.dumps(report, indent=2)
    (root / "comparison.json").write_text(report_text + "\n")
    print(report_text, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare paired OmniEcho closed-loop policy outcomes.")
    parser.add_argument("data", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    run(args.data, args.root, args.seed, args.draws)
