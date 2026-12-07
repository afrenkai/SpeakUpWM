import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile
from stage2.configs.policy import NavigationTrainingReport
from stage2.data.omniecho_nav_types import NavigationEffect, NavigationRunMetrics, NavigationTrial
from stage2.evals.nav_policy_compare import load_policy_results


def save(figure: Figure, output: Path, name: str) -> None:
    for extension, options in (("svg", {}), ("png", {"dpi": 240})):
        figure.savefig(output / f"{name}.{extension}", bbox_inches="tight", **options)
    plt.close(figure)


def trial_frame(rows: list[NavigationTrial]) -> pd.DataFrame:
    return pd.DataFrame(rows).set_index(["scene", "episode"]).sort_index()


def plot_outcomes(
    closed_loop: dict[str, NavigationRunMetrics], output: Path, labels: dict[str, str], colors: dict[str, str]
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), layout="constrained")
    arms = list(labels)
    stereo = closed_loop["speakup_stereo"]
    for panel, metric, title in ((axes[0], "success", "Goal success"), (axes[1], "spl", "Path efficiency (SPL)")):
        values = [closed_loop[arm][metric] for arm in arms]
        panel.barh(range(len(arms)), values, color=[colors[arm] for arm in arms], height=0.53)
        panel.set_yticks(range(len(arms)), [labels[arm] for arm in arms])
        panel.invert_yaxis()
        limit = max(max(values), 0.05)
        panel.set_xlim(0, limit * 1.42)
        panel.set_title(title, loc="left")
        panel.grid(axis="x", alpha=0.23)
        if metric == "success":
            panel.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for index, value in enumerate(values):
            episodes = closed_loop[arms[index]]["episodes"]
            count = round(value * episodes)
            label = f"{value:.1%} ({count}/{episodes})" if metric == "success" else f"{value:.3f}"
            panel.text(value + 0.025 * limit, index, label, va="center", fontsize=9)
    figure.suptitle(
        f"Closed-loop navigation on {stereo['episodes']} episodes across {stereo['scenes']} held-out scenes",
        x=0.02,
        ha="left",
        fontweight="bold",
    )
    save(figure, output, "01-heldout-outcomes")


def plot_effects(
    effects: dict[str, dict[str, NavigationEffect]], output: Path, labels: dict[str, str], colors: dict[str, str]
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.15), layout="constrained")
    arms = ("speakup_video", "vjepa21_b")
    for panel, metric, title in (
        (axes[0], "success", "Success gain (percentage points)"),
        (axes[1], "spl", "SPL gain"),
    ):
        scale = 100 if metric == "success" else 1
        panel.axvline(0, color="#64748B", linewidth=1, linestyle="--")
        for index, arm in enumerate(arms):
            result = effects[arm][metric]
            gain = scale * result["scene_mean_gain"]
            lower, upper = (scale * bound for bound in result["paired_scene_bootstrap_95_percent"])
            panel.errorbar(
                gain, index, xerr=[[gain - lower], [upper - gain]], fmt="o", color=colors[arm], capsize=4, linewidth=2
            )
            text = (
                f"{gain:+.1f} [{lower:+.1f}, {upper:+.1f}]"
                if metric == "success"
                else f"{gain:+.3f} [{lower:+.3f}, {upper:+.3f}]"
            )
            panel.text(gain, index - 0.24, text, va="center", ha="center", fontsize=8.5)
        panel.set_yticks(range(len(arms)), [labels[arm] for arm in arms])
        panel.set_ylim(1.42, -0.49)
        panel.margins(x=0.18)
        panel.grid(axis="x", alpha=0.23)
        panel.set_title(title, loc="left")
    figure.suptitle(
        "Stereo SpeakUp minus each control · 95% paired scene bootstrap intervals", x=0.02, ha="left", fontweight="bold"
    )
    save(figure, output, "02-paired-effects")


def plot_scenes(trials: dict[str, pd.DataFrame], output: Path, labels: dict[str, str], colors: dict[str, str]) -> None:
    counts = {arm: frame.groupby(level="scene")["success"].sum() for arm, frame in trials.items()}
    scenes = list(counts["speakup_stereo"].index)
    totals = trials["speakup_stereo"].groupby(level="scene").size()
    figure, panel = plt.subplots(figsize=(9.0, 4.45), layout="constrained")
    offsets = np.linspace(-0.24, 0.24, len(labels))
    rows = np.arange(len(scenes))
    for index, arm in enumerate(labels):
        panel.barh(
            rows + offsets[index], counts[arm].reindex(scenes), height=0.22, color=colors[arm], label=labels[arm]
        )
    panel.set_yticks(rows, [f"Scene {scene.removeprefix('scene_')} (n={totals[scene]})" for scene in scenes])
    panel.invert_yaxis()
    panel.xaxis.set_major_locator(MaxNLocator(integer=True))
    panel.set_xlabel("Successful episodes")
    panel.set_title("Success by held-out scene", loc="left", fontweight="bold", pad=36)
    panel.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncols=3, frameon=False, borderaxespad=0)
    panel.grid(axis="x", alpha=0.23)
    save(figure, output, "03-per-scene-outcomes")


def plot_training(root: Path, output: Path, labels: dict[str, str], colors: dict[str, str]) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.7), layout="constrained")
    for arm, label in labels.items():
        report = NavigationTrainingReport.model_validate_json((root / arm / "training.json").read_text())
        epoch = report.best_epoch
        for panel, values, ylabel in (
            (axes[0], [row.nll for row in report.validation], "Negative log likelihood"),
            (axes[1], [row.action_accuracy for row in report.validation], "Action accuracy"),
        ):
            panel.plot(range(1, len(values) + 1), values, color=colors[arm], label=label, linewidth=2)
            panel.scatter(epoch, values[epoch - 1], color=colors[arm], edgecolor="white", zorder=4, s=46)
            panel.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
            panel.set_xlabel("Epoch")
            panel.set_ylabel(ylabel)
            panel.grid(alpha=0.24)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    figure.suptitle(
        "Teacher-forced validation · dots mark the selected checkpoints", x=0.02, ha="left", fontweight="bold"
    )
    save(figure, output, "04-validation-curves")


def plot_progress(
    trials: dict[str, pd.DataFrame], output: Path, labels: dict[str, str], colors: dict[str, str]
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 4.0), layout="constrained")
    cumulative, paired = axes
    for arm, frame in trials.items():
        distances = np.sort(frame["final_distance_m"].dropna().to_numpy())
        cumulative.step(
            distances,
            np.arange(1, len(distances) + 1) / len(distances),
            where="post",
            label=labels[arm],
            color=colors[arm],
            linewidth=2,
        )
    cumulative.axvline(1, color="#64748B", linestyle="--", linewidth=1)
    cumulative.text(1.18, 0.88, "1 m goal radius", fontsize=8, color="#475569")
    cumulative.set(xlabel="Final geodesic distance (m)", ylabel="Fraction of episodes within distance", ylim=(0, 1.02))
    cumulative.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    cumulative.legend(frameon=False, fontsize=8, loc="lower right")
    stereo = trials["speakup_stereo"]
    video = trials["speakup_video"].reindex(stereo.index)
    wins = stereo["success"].astype(bool)
    paired.scatter(
        video.loc[~wins, "final_distance_m"],
        stereo.loc[~wins, "final_distance_m"],
        s=14,
        alpha=0.42,
        color="#64748B",
        label="Stereo trial failed",
    )
    paired.scatter(
        video.loc[wins, "final_distance_m"],
        stereo.loc[wins, "final_distance_m"],
        s=21,
        alpha=0.78,
        color=colors["speakup_stereo"],
        label="Stereo trial succeeded",
    )
    limit = max(stereo["final_distance_m"].max(), video["final_distance_m"].max()) * 1.04
    paired.plot([0, limit], [0, limit], linestyle="--", linewidth=1, color="#64748B")
    paired.set(
        xlabel="Video-only final distance (m)",
        ylabel="Stereo final distance (m)",
        xlim=(0, limit),
        ylim=(0, limit),
        aspect="equal",
    )
    paired.legend(frameon=False, fontsize=8, loc="upper left")
    for panel in axes:
        panel.grid(alpha=0.22)
    figure.suptitle(
        "Distance to the goal when each policy stopped or reached the action limit",
        x=0.02,
        ha="left",
        fontweight="bold",
    )
    save(figure, output, "05-final-distance")


def select_examples(expert: pd.DataFrame, trials: dict[str, pd.DataFrame], output: Path) -> None:
    stereo = trials["speakup_stereo"]
    video = trials["speakup_video"].reindex(stereo.index)
    eligible = stereo.index[stereo["success"] & ~video["success"]]
    descriptors = pd.DataFrame(
        {
            "expert_path_m": expert["path_length_m"],
            "stereo_spl": stereo["spl"],
            "video_final_m": video["final_distance_m"],
        }
    ).loc[eligible]
    center = descriptors.median()
    scale = (descriptors - center).abs().median().clip(lower=1e-6)
    ranking = ((descriptors - center).abs() / scale).sum(axis=1).rename("distance_from_median").reset_index()
    chosen = ranking.sort_values(["distance_from_median", "scene", "episode"]).drop_duplicates("scene").head(2)
    examples = []
    for item in chosen.itertuples(index=False):
        key = (item.scene, item.episode)
        examples.append(
            {
                "scene": item.scene,
                "episode": item.episode,
                "expert_path_m": float(expert.loc[key, "path_length_m"]),
                "stereo": stereo.loc[key].to_dict(),
                "video_only": video.loc[key].to_dict(),
            }
        )
    report = {
        "eligible_audio_wins": len(eligible),
        "selection": "Nearest to the medians of expert path length, stereo SPL and video-only remaining distance, with each measure scaled by its median absolute deviation. At most one episode per scene.",
        "examples": examples,
    }
    (output / "example-selection.json").write_text(json.dumps(report, indent=2) + "\n")
    if not examples:
        return
    figure, axes = plt.subplots(1, len(examples), figsize=(9.3, 3.05), layout="constrained", squeeze=False)
    largest = max(example[arm]["final_distance_m"] for example in examples for arm in ("stereo", "video_only"))
    for index, example in enumerate(examples):
        panel = axes[0, index]
        scene, episode = example["scene"], example["episode"]
        final = [example["stereo"]["final_distance_m"], example["video_only"]["final_distance_m"]]
        panel.axvspan(0, 1, color="#DFEFED", label="1 m goal radius")
        panel.barh((0, 1), final, height=0.42, color=("#0072B2", "#CB6228"))
        for line, value in enumerate(final):
            panel.text(value + 0.07, line, f"{value:.2f} m", va="center", fontsize=9)
        panel.set_yticks((0, 1), ("Stereo", "Video only"))
        panel.invert_yaxis()
        panel.set_xlim(0, max(largest, 1) * 1.25)
        panel.set_xlabel("Final geodesic distance (m)")
        panel.grid(axis="x", alpha=0.22)
        panel.set_title(f"Scene {scene.removeprefix('scene_')} · episode {episode}", loc="left")
    axes[0, -1].legend(loc="lower right", frameon=False, fontsize=8)
    figure.suptitle("Paired outcomes for two illustrative stereo successes", x=0.02, ha="left", fontweight="bold")
    save(figure, output, "06-example-endpoints")


def plot_benchmark(root: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "svg.fonttype": "none",
            "text.color": "#172234",
            "axes.labelcolor": "#172234",
            "axes.titlecolor": "#172234",
        }
    )
    labels = {"speakup_stereo": "SpeakUp stereo", "speakup_video": "SpeakUp video only", "vjepa21_b": "V-JEPA 2.1-B"}
    colors = {"speakup_stereo": "#0072B2", "speakup_video": "#CB6228", "vjepa21_b": "#20836F"}
    comparison = json.loads((root / "comparison.json").read_text())
    reports = load_policy_results(root, tuple(labels))
    trials = {arm: trial_frame(reports[arm]["trials"]) for arm in labels}
    plot_outcomes(comparison["closed_loop"], output, labels, colors)
    plot_effects(comparison["stereo_minus_control"], output, labels, colors)
    plot_scenes(trials, output, labels, colors)
    plot_training(root, output, labels, colors)
    plot_progress(trials, output, labels, colors)
    select_examples(trial_frame(reports["expert"]["trials"]), trials, output)


def load_trace(path: Path) -> dict[str, NDArray]:
    with np.load(path) as source:
        return {name: source[name] for name in source.files}


def reached(trace: dict[str, NDArray]) -> bool:
    return bool(trace["action"][-1] == "stop" and trace["distance_m"][-1] < trace["radius"])


def make_video(
    scene: str,
    episode: int,
    stereo: dict[str, NDArray],
    video: dict[str, NDArray],
    output: Path,
    fps: int,
) -> None:
    width, height = 1280, 614
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    label = ImageFont.truetype("DejaVuSans-Bold.ttf", 29)
    small = ImageFont.truetype("DejaVuSans.ttf", 16)
    header, footer = 79, 559
    traces = (stereo, video)
    end_steps = tuple(len(trace["action"]) - 1 for trace in traces)
    with TemporaryDirectory() as path:
        audio = Path(path) / "opening.wav"
        wave = stereo["opening_audio"].astype(np.float32)
        if wave.ndim != 2 or wave.shape[1] != 2 or not len(wave):
            raise ValueError("The stereo replay must include its opening two-channel observation.")
        peak = float(np.abs(wave).max())
        playback = wave * (0.70 / peak) if peak > 0 else wave
        wavfile.write(audio, int(stereo["sample_rate"]), playback)
        command = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-i",
            str(audio),
            "-af",
            "apad",
            "-shortest",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(output),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as pipe:
            assert pipe.stdin is not None
            for frame in range(max(end_steps) + 1 + fps * 2):
                step = max(0, frame - fps)
                canvas = Image.new("RGB", (width, height), "#0F1928")
                draw = ImageDraw.Draw(canvas)
                for panel, trace in enumerate(traces):
                    column = panel * 640
                    last = end_steps[panel]
                    index = min(step, last)
                    canvas.paste(Image.fromarray(trace["rgb"][index]), (column, header))
                    tag = "SpeakUp stereo" if panel == 0 else "SpeakUp video only"
                    accent = "#75CDFA" if panel == 0 else "#FFB78F"
                    draw.rectangle((column, header - 4, column + 639, header - 1), fill=accent)
                    draw.text((column + 20, 9), tag, font=label, fill="white")
                    meta = (
                        "Opening stereo observation"
                        if panel == 0 and frame < fps
                        else f"Scene {scene.removeprefix('scene_')}   ·   Episode {episode}   ·   Policy replay"
                    )
                    draw.text((column + 20, 48), meta, font=small, fill="#C7D4E4")
                    action = str(trace["action"][index]).capitalize()
                    if index == last:
                        action = (
                            "Reached goal"
                            if reached(trace)
                            else ("Action limit" if action == "Limit" else "Stopped outside goal")
                        )
                    draw.text((column + 20, footer + 15), f"Step {index:02d}   ·   {action}", font=font, fill=accent)
                    draw.text(
                        (column + 620, footer + 16),
                        f"{trace['distance_m'][index]:.2f} m to goal",
                        font=small,
                        fill="white",
                        anchor="ra",
                    )
                draw.line((639, 0, 639, height), fill="#344455", width=2)
                pipe.stdin.write(canvas.tobytes())
            pipe.stdin.close()
            if pipe.wait() != 0:
                raise RuntimeError(f"FFmpeg could not encode episode {episode}.")


def render(selection: Path, raw: Path, figures: Path, output: Path, fps: int) -> None:
    examples = json.loads(selection.read_text())["examples"]
    figure, axes = plt.subplots(len(examples), 2, figsize=(9.7, 7.6), layout="constrained", squeeze=False)
    output.mkdir(parents=True, exist_ok=True)
    for row, example in enumerate(examples):
        scene, episode = example["scene"], int(example["episode"])
        name = f"{scene}-{episode}"
        stereo, video = (load_trace(raw / arm / f"{name}.npz") for arm in ("speakup_stereo", "speakup_video"))
        if not reached(stereo) or reached(video):
            raise ValueError(f"The replays of {name} must contain a stereo success and a video-only failure.")
        make_video(scene, episode, stereo, video, output / f"{name}.mp4", fps)
        if not np.allclose(stereo["position"][0], video["position"][0]) or not np.allclose(
            stereo["goal"], video["goal"]
        ):
            raise ValueError(f"The policies must share the start and goal for {name}.")
        floor, distance = axes[row]
        for trace, title, color in ((stereo, "SpeakUp stereo", "#0072B2"), (video, "SpeakUp video only", "#CB6228")):
            path = trace["position"]
            floor.plot(path[:, 0], path[:, 2], color=color, label=title, linewidth=2.2, alpha=0.90)
            floor.scatter(path[-1, 0], path[-1, 2], color=color, edgecolor="white", zorder=4, s=45)
            steps = np.arange(len(trace["distance_m"]))
            distance.plot(steps, trace["distance_m"], color=color, linewidth=2.1, label=title)
            distance.scatter(steps[-1], trace["distance_m"][-1], color=color, edgecolor="white", zorder=4, s=43)
        goal = stereo["goal"]
        start = stereo["position"][0]
        floor.scatter(goal[0], goal[2], color="#1F2937", marker="*", s=103, label="Goal", zorder=5)
        floor.scatter(start[0], start[2], facecolor="white", edgecolor="#1F2937", s=52, label="Shared start", zorder=5)
        floor.set(xlabel="Scene x (m)", ylabel="Scene z (m)", aspect="equal")
        floor.set_title(f"Scene {scene.removeprefix('scene_')} · episode {episode}", loc="left", fontweight="bold")
        distance.axhline(float(stereo["radius"]), linestyle="--", color="#64748B", linewidth=1.1, label="Goal radius")
        distance.set(xlabel="Action index", ylabel="Geodesic distance to goal (m)")
        if row == 0:
            floor.legend(frameon=False, fontsize=8, loc="best")
            distance.legend(frameon=False, fontsize=8, loc="best")
        for panel in (floor, distance):
            panel.grid(alpha=0.22)
            panel.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Two held-out policy replays with stereo successes", x=0.02, ha="left", fontweight="bold")
    save(figure, figures, "07-example-trajectories")


def command_line() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("plots", help="Plot the benchmark scores and select paired replays.")
    command.add_argument("root", type=Path)
    command.add_argument("output", type=Path)

    command = commands.add_parser("examples", help="Render the paired navigation replays.")
    for argument in ("selection", "raw", "figures", "output"):
        command.add_argument(argument, type=Path)
    command.add_argument("--fps", type=int, default=4)

    args = parser.parse_args()
    if args.command == "plots":
        plot_benchmark(args.root, args.output)
    elif args.command == "examples":
        render(args.selection, args.raw, args.figures, args.output, args.fps)


if __name__ == "__main__":
    command_line()
