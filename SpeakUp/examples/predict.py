import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from einops import rearrange, repeat
from safetensors.torch import save_file
from torch import Tensor
from SpeakUp.models.speakup import SpeakUp
from SpeakUp.utils.example_read import ClipReader
from SpeakUp.utils.hub import SpeakUpConfig


def load_forecast_model(location: str, image_size: int | None) -> SpeakUp:
    """
    Load weights and optionally resize the grid.

    @param: location - Local checkpoint or Hub repository. (str)
    @param: image_size - Optional square input size in pixels. (int | None)

    Returns:
        SpeakUp - Loaded predictor with a matching patch grid.
    """
    if image_size is None:
        return SpeakUp.from_pretrained(location, strict=True)

    config = SpeakUpConfig.from_pretrained(location)
    config.resize(image_size)
    return SpeakUp.from_pretrained(location, encoder=config.encoder, model=config.model, strict=True)


@torch.no_grad()
def rollout(
    model: SpeakUp,
    context_video: Tensor,
    context_audio: Tensor,
    horizon: int,
    *,
    futures: int = 1,
    steps: int = 8,
    seed: int = 67,
) -> Iterator[tuple[Tensor, Tensor]]:
    """
    Yield blocks, feeding each sample its own predictions.

    The horizon counts frames across all blocks. With a block size of 28, a 35-frame request yields 28
    frames and then 7. Each draw keeps its own rolling context.

    @param: model - Model that generates each block. (SpeakUp)
    @param: context_video - Observed video patch features. (Tensor)
    @param: context_audio - Observed audio features. (Tensor)
    @param: horizon - Total future frames to generate. (int)
    @param: futures - Independent trajectories per input. (int)
    @param: steps - Euler iterations per block. (int)
    @param: seed - Initial random seed. (int)

    Returns:
        tuple[Tensor, Tensor] - Video and audio blocks with a separate trajectory axis, trimmed to the
        remaining horizon.

    Raises:
        ValueError: If a sampling count is invalid or the opening has the wrong length.
    """
    context = model.encoder_config.context_frames
    block_size = model.encoder_config.total_frames - context
    if min(horizon, block_size, futures, steps) < 1:
        raise ValueError("The horizon, block size, futures, and solver steps must be positive.")
    if context_video.shape[1] != context or context_audio.shape[:2] != context_video.shape[:2]:
        raise ValueError("Pass exactly the configured context steps in both modalities.")
    # Fold futures into the batch so each trajectory keeps its own rolling history.
    video_history, audio_history = (
        repeat(history, "batch ... -> (batch future) ...", future=futures) for history in (context_video, context_audio)
    )
    for block, start in enumerate(range(0, horizon, block_size)):
        video, audio = model.generate(video_history, audio_history, 1, steps, seed + block)
        length = min(block_size, horizon - start)
        predicted_video, predicted_audio = (
            rearrange(draw[:, :, :length], "(batch future) 1 time ... -> batch future time ...", future=futures)
            for draw in (video, audio)
        )
        yield predicted_video, predicted_audio
        video_history = torch.cat((video_history, video[:, 0]), dim=1)[:, -context:]
        audio_history = torch.cat((audio_history, audio[:, 0]), dim=1)[:, -context:]


def forecast_window(
    model: SpeakUp,
    clip: ClipReader,
    device: torch.device,
    start: float,
    steps: int,
    futures: int,
    seed: int,
    *,
    bfloat16: bool = False,
) -> dict[str, Tensor]:
    """
    Split one encoded clip into observations and a recorded future, then predict from the observations.

    The returned predictions have an extra sample axis after the batch axis. Each sample is compared with
    the same recorded future.

    @param: model - Forecast model. (SpeakUp)
    @param: clip - Recording to sample. (ClipReader)
    @param: device - Device holding the model. (torch.device)
    @param: start - Window start in seconds. (float)
    @param: steps - Euler iterations per forecast. (int)
    @param: futures - Samples per opening. (int)
    @param: seed - Noise seed. (int)
    @param: bfloat16 - Enable bfloat16 autocast on CUDA. (bool)

    Returns:
        dict[str, Tensor] - Observed, recorded and predicted video and audio features.
    """
    frames, waveform = clip.read(start, model.encoder_config.total_frames)
    video, audio = model.encode(frames.to(device), waveform.to(device))
    context = model.encoder_config.context_frames
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bfloat16 and device.type == "cuda"):
        predicted_video, predicted_audio = model.generate(
            video[:, :context], audio[:, :context], futures=futures, steps=steps, seed=seed
        )
    return {
        "context_video": video[:, :context],
        "context_audio": audio[:, :context],
        "recorded_video": video[:, context:],
        "recorded_audio": audio[:, context:],
        "predicted_video": predicted_video,
        "predicted_audio": predicted_audio,
    }


def save_latents(path: Path, latents: dict[str, Tensor], metadata: dict[str, str]) -> None:
    """
    Write a temporary file and replace the destination.

    @param: path - Destination safetensors file. (Path)
    @param: latents - Named feature tensors. (dict[str, Tensor])
    @param: metadata - String metadata stored alongside the tensors. (dict[str, str])

    Returns:
        None - The completed tensor file replaces the destination.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        save_file({name: tensor.detach().cpu().contiguous() for name, tensor in latents.items()}, staged, metadata)
        staged.replace(path)


def run_long_clip(
    model: SpeakUp,
    clip: ClipReader,
    output: Path | None,
    device: torch.device,
    *,
    start: float,
    horizon: int | None,
    stride: int | None,
    steps: int,
    futures: int,
    seed: int,
    save_windows: bool,
) -> None:
    """
    Scan a recording for prediction errors or generate a longer sequence from one opening.

    With no horizon, each window starts from recorded frames and reports video and audio errors. A horizon
    in frames switches to rolling predictions and reports the length and shape of each block instead.

    @param: model - Forecast model. (SpeakUp)
    @param: clip - Recording supplying the observations. (ClipReader)
    @param: output - Optional directory for tensor files. (Path | None)
    @param: device - Model device. (torch.device)
    @param: start - Initial offset in seconds. (float)
    @param: horizon - Future frames to generate, or None to scan recorded windows. (int | None)
    @param: stride - Frame spacing between scan windows, defaulting to one forecast block. (int | None)
    @param: steps - Euler iterations per prediction. (int)
    @param: futures - Trajectories per opening. (int)
    @param: seed - Seed for the first prediction. (int)
    @param: save_windows - Save predictions for each scanned window. (bool)

    Returns:
        None - The report is printed as JSON and optional tensor files are written to disk.

    Raises:
        ValueError: If the forecast is empty or no complete scan window fits.
    """
    config = model.encoder_config
    context = config.context_frames
    block_size = config.total_frames - context
    if block_size < 1:
        raise ValueError("Use a model with a positive forecast window.")
    mode = "scan" if horizon is None else "generate"
    report: dict[str, object] = {
        "mode": mode,
        "seed": seed,
        "video_rate": config.video_rate,
        "context_steps": context,
        "block_steps": block_size,
        "media_end_seconds": clip.end,
        "start_seconds": start,
    }
    records = []
    if horizon is None:
        for index, offset in enumerate(clip.starts(start, block_size if stride is None else stride)):
            latents = forecast_window(model, clip, device, offset, steps, futures, seed + index)
            errors = {
                f"{name}_mae": (latents[f"predicted_{name}"] - latents[f"recorded_{name}"][:, None]).abs().mean().item()
                for name in ("video", "audio")
            }
            records.append(
                {
                    "start_seconds": offset,
                    "forecast_starts_after_seconds": offset + context / config.video_rate,
                    **errors,
                }
            )
            if save_windows and output is not None:
                save_latents(
                    output / f"{index:05d}.safetensors",
                    {name: tensor for name, tensor in latents.items() if name.startswith("predicted_")},
                    {"seed": str(seed + index), "window_start_seconds": str(offset)},
                )
    else:
        frames, waveform = clip.read(start, context, silent_steps=1)
        video, audio = model.encode(frames.to(device), waveform.to(device))
        offset = 0
        for index, (prediction, soundtrack) in enumerate(
            rollout(model, video, audio[:, :context], horizon, futures=futures, steps=steps, seed=seed)
        ):
            length = prediction.shape[2]
            record: dict[str, object] = {
                "start_step": offset,
                "steps": length,
                "video_shape": list(prediction.shape),
                "audio_shape": list(soundtrack.shape),
            }
            if output is not None:
                name = f"{index:05d}.safetensors"
                save_latents(
                    output / name,
                    {"predicted_video": prediction, "predicted_audio": soundtrack},
                    {
                        "seed": str(seed + index),
                        "generated_start_step": str(offset),
                        "video_rate": str(config.video_rate),
                    },
                )
                record["file"] = name
            records.append(record)
            offset += length
    if not records:
        raise ValueError("No complete prediction windows fit at this start time.")
    report["windows" if horizon is None else "blocks"] = records
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict audio-visual latent futures from a video file.")
    parser.add_argument("video", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scan", action="store_true", help="Forecast from successive observed windows.")
    mode.add_argument("--horizon", type=int, help="Generate this many future steps from one observed window.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Save a single forecast to a file or --horizon and --save-windows blocks to a directory.",
    )
    parser.add_argument("--start", type=float, default=0.0, help="Clip start in seconds.")
    parser.add_argument("--steps", type=int, default=8, help="Euler steps per forecast.")
    parser.add_argument("--futures", type=int, default=1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stride", type=int, help="Scan stride in model steps.")
    parser.add_argument("--save-windows", action="store_true", help="Save the forecasts from each scan window.")
    parser.add_argument("--model", default="afrenkai/speakup", help="Hugging Face repository or local model directory.")
    parser.add_argument("--image-size", type=int, help="Override the square encoder input size and patch grid.")
    args = parser.parse_args()
    long_mode = args.scan or args.horizon is not None
    if args.save_windows and not args.scan:
        parser.error("Use --save-windows with --scan.")
    if args.save_windows and args.output is None:
        parser.error("Set --output to a directory for --save-windows.")
    if min(args.steps, args.futures) < 1 or (args.horizon is not None and args.horizon < 1):
        parser.error("Steps, futures, and the generation horizon must be positive.")
    seed = args.seed if args.seed is not None else (67 if long_mode else 0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_forecast_model(args.model, args.image_size).to(device).eval()
    reader = ClipReader(args.video, model.encoder_config)
    with torch.inference_mode():
        if long_mode:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                run_long_clip(
                    model,
                    reader,
                    args.output,
                    device,
                    start=args.start,
                    horizon=args.horizon,
                    stride=args.stride,
                    steps=args.steps,
                    futures=args.futures,
                    seed=seed,
                    save_windows=args.save_windows,
                )
        else:
            latents = forecast_window(
                model, reader, device, args.start, args.steps, args.futures, seed, bfloat16=args.image_size is not None
            )
            rate = model.encoder_config.video_rate
            if args.output is not None:
                save_latents(
                    args.output,
                    latents,
                    {
                        "model": args.model,
                        "clip_start_seconds": str(args.start),
                        "video_rate": str(rate),
                        "sampling_steps": str(args.steps),
                        "seed": str(seed),
                    },
                )
                print(f"saved latents to {args.output}")
            observed_steps = latents["context_video"].shape[1]
            forecast_steps = latents["predicted_video"].shape[2]
            print(f"seen {observed_steps / rate:.1f} s, predicted {forecast_steps / rate:.1f} s")
            for name in ("video", "audio"):
                print(f"predicted {name} latents {tuple(latents[f'predicted_{name}'].shape)}")
            for name in ("video", "audio"):
                truth = latents[f"recorded_{name}"]
                predicted = latents[f"predicted_{name}"]
                last = latents[f"context_{name}"][:, -1:]
                print(f"{name} error, model:           {(predicted - truth[:, None]).abs().mean():.4f}")
                print(f"{name} error, copy last frame: {(last - truth).abs().mean():.4f}")
