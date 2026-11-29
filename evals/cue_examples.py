import argparse
import json
from pathlib import Path
import av
import pandas
import torch
from einops import rearrange, reduce
from torch import Tensor
from configs.loading import load_run_settings
from data.clips import WindowDataset, key_examples
from data.control_types import ControlLayout
from training.training_types import PretrainConfig


def stereo_level(waveform: Tensor, step_samples: int) -> Tensor:
    steps = waveform.shape[-1] // step_samples
    energy = reduce(
        waveform[:2, : steps * step_samples].double().square(),
        "channel (step sample) -> channel step",
        "mean",
        step=steps,
    )
    return (10 * torch.log10((energy[0] + 1e-12) / (energy[1] + 1e-12))).float()


def write_clip(path: Path, frames: Tensor, waveform: Tensor, video_rate: int, sample_rate: int) -> None:
    pixels = rearrange(frames, "time channel height width -> time height width channel")
    with av.open(str(path), mode="w") as container:
        video_stream = container.add_stream("libx264", rate=video_rate)
        video_stream.width, video_stream.height, video_stream.pix_fmt = pixels.shape[2], pixels.shape[1], "yuv420p"
        audio_stream = container.add_stream("aac", rate=sample_rate, layout="stereo")
        for image in pixels.numpy():
            container.mux(video_stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        container.mux(video_stream.encode())
        samples = waveform[:2].float().contiguous().numpy()
        for offset in range(0, samples.shape[1], 1024):
            chunk = av.AudioFrame.from_ndarray(
                samples[:, offset : offset + 1024].copy(), format="fltp", layout="stereo"
            )
            chunk.sample_rate = sample_rate
            container.mux(audio_stream.encode(chunk))
        container.mux(audio_stream.encode())


def main(config_path: Path, candidates: Path, output: Path, videos: int, overrides: list[str]) -> None:
    config = PretrainConfig.model_validate(load_run_settings(config_path, overrides))
    encoder = config.encoder.resolve(bfloat16=False)
    table = pandas.read_csv(candidates)
    dataset = WindowDataset(
        key_examples("opencs2", config.data.sources["opencs2"], table.media_id.tolist()),
        table.start.tolist(),
        config.data.model_copy(update={"mirror_probability": 0.0}),
        encoder,
        config.encoder.total_frames,
        ControlLayout(),
    )
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, window in enumerate(table.itertuples()):
        sample = dataset.sample(index, torch.Generator(), window.start)
        if sample is None:
            continue
        waveform = sample["waveform"][:, encoder.audio_history_samples :]
        level = stereo_level(waveform, encoder.step_samples)
        last_second = float(level[encoder.context_frames - 10 : encoder.context_frames].mean())
        whole_context = float(level[: encoder.context_frames].mean())
        row = {
            **{name: getattr(window, name) for name in table.columns},
            "level_last_second_db": last_second,
            "level_context_db": whole_context,
            "louder_side_matches_enemy": (last_second > 0) == (window.side == "left"),
            "level_trace_db": level.tolist(),
        }
        if index < videos:
            name = f"{index:02d}_{window.media_id}_{window.start:.1f}_{window.cue}_{window.side}.mp4"
            write_clip(output / name, sample["frames"], waveform, encoder.video_rate, encoder.loading_sample_rate)
            row["video"] = name
        rows.append(row)
        print(f"{window.media_id} {window.start:.1f} {window.cue} enemy {window.side} level {last_second:+.2f} dB")
    agreement = pandas.DataFrame(rows).groupby("cue").louder_side_matches_enemy.agg(["mean", "count"])
    print(agreement.to_string(), flush=True)
    (output / "examples.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--videos", type=int, default=12)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    main(args.config, args.candidates, args.output, args.videos, args.overrides)
