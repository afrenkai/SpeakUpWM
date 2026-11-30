import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from safetensors.torch import save_file
from transformers import AutoModel
from utils.example_read import read_clip


def main(
    path: Path,
    start: float,
    sampling_steps: int,
    n_futures: int,
    *,
    output: Path | None = None,
    seed: int = 0,
    model_source: str = "afrenkai/speakup",
) -> None:
    """Predict latent futures and score them against the recorded future.

    Read the clip from start seconds. When output is set, save the normalized
    context, recorded future, and predicted futures in one safetensors file.
    """
    if min(sampling_steps, n_futures) < 1:
        raise ValueError("Steps and futures must each be at least one.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AutoModel.from_pretrained(model_source, trust_remote_code=True).to(device).eval()
    config = model.encoder_config

    frames, waveform = read_clip(path, start, config)
    video, audio = model.encode(frames.to(device), waveform.to(device))

    context_steps = config.context_frames
    context_video, recorded_video = video[:, :context_steps], video[:, context_steps:]
    context_audio, recorded_audio = audio[:, :context_steps], audio[:, context_steps:]

    predicted_video, predicted_audio = model.generate(
        context_video, context_audio, futures=n_futures, steps=sampling_steps, seed=seed
    )

    if output is not None:
        latents = {
            "context_video": context_video,
            "context_audio": context_audio,
            "recorded_video": recorded_video,
            "recorded_audio": recorded_audio,
            "predicted_video": predicted_video,
            "predicted_audio": predicted_audio,
        }
        metadata = {
            "model": model_source,
            "clip_start_seconds": str(start),
            "video_rate": str(config.video_rate),
            "sampling_steps": str(sampling_steps),
            "seed": str(seed),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as directory:
            staged = Path(directory) / output.name
            save_file({name: tensor.detach().cpu().contiguous() for name, tensor in latents.items()}, staged, metadata)
            staged.replace(output)
        print(f"saved latents to {output}")

    last_video, last_audio = context_video[:, -1:], context_audio[:, -1:]
    print(
        f"seen {context_steps / config.video_rate:.1f} s, predicted {predicted_video.shape[2] / config.video_rate:.1f} s"
    )
    print(f"predicted video latents {tuple(predicted_video.shape)}")
    print(f"predicted audio latents {tuple(predicted_audio.shape)}")
    print(f"video error, model:           {(predicted_video - recorded_video[:, None]).abs().mean():.4f}")
    print(f"video error, copy last frame: {(last_video - recorded_video).abs().mean():.4f}")
    print(f"audio error, model:           {(predicted_audio - recorded_audio[:, None]).abs().mean():.4f}")
    print(f"audio error, copy last frame: {(last_audio - recorded_audio).abs().mean():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict audio-visual latent futures from a video file.")
    parser.add_argument("video", type=Path, help="Video file with an audio track")
    parser.add_argument("--start", type=float, default=0.0, help="Clip start in seconds")
    parser.add_argument("--steps", type=int, default=8, help="Euler steps per future")
    parser.add_argument("--futures", type=int, default=1, help="Number of futures to sample")
    parser.add_argument("--output", type=Path, help="Save the normalized latents to a safetensors file")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the initial noise")
    parser.add_argument("--model", default="afrenkai/speakup", help="Hugging Face repository or local model directory")
    args = parser.parse_args()
    main(args.video, args.start, args.steps, args.futures, output=args.output, seed=args.seed, model_source=args.model)
