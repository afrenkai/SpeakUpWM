import argparse
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from configs.loading import load_run_settings
from data.clips import build_dataset
from data.control_types import ControlLayout
from models.joint_encoder import JointEncoder
from training.training_types import PretrainConfig


def timed_loader(loader: DataLoader, batches: int) -> tuple[float, list[dict[str, torch.Tensor]]]:
    kept = []
    iterator = iter(loader)
    kept.append(next(iterator))
    start = time.perf_counter()
    clips = 0
    for index, batch in enumerate(iterator):
        clips += batch["frames"].shape[0]
        if index < 4:
            kept.append(batch)
        if index + 1 >= batches:
            break
    return clips / (time.perf_counter() - start), kept


@torch.no_grad()
def timed_encoder(encoder: JointEncoder, batches: list[dict[str, torch.Tensor]], device: torch.device) -> float:
    for batch in batches[:1]:
        encoder.encode(batch["frames"].to(device), batch["waveform"].to(device).float())
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    clips = 0
    for repeat in range(3):
        for batch in batches:
            encoder.encode(batch["frames"].to(device), batch["waveform"].to(device).float())
            clips += batch["frames"].shape[0]
    torch.cuda.synchronize(device)
    return clips / (time.perf_counter() - start)


@torch.no_grad()
def timed_parts(
    encoder: JointEncoder, batches: list[dict[str, torch.Tensor]], device: torch.device
) -> tuple[float, float]:
    frames = [batch["frames"].to(device) for batch in batches]
    waveforms = [batch["waveform"].to(device).float() for batch in batches]
    encoder.encode_video(frames[0])
    encoder.encode_audio(waveforms[0])
    rates = []
    for part, inputs in ((encoder.encode_video, frames), (encoder.encode_audio, waveforms)):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        clips = 0
        for repeat in range(3):
            for tensor in inputs:
                part(tensor)
                clips += tensor.shape[0]
        torch.cuda.synchronize(device)
        rates.append(clips / (time.perf_counter() - start))
    return rates[0], rates[1]


@torch.no_grad()
def timed_pipeline(loader: DataLoader, encoder: JointEncoder, batches: int, device: torch.device) -> float:
    iterator = iter(loader)
    next(iterator)
    start = time.perf_counter()
    clips = 0
    for index, batch in enumerate(iterator):
        encoder.encode(batch["frames"].to(device, non_blocking=True), batch["waveform"].to(device).float())
        clips += batch["frames"].shape[0]
        if index + 1 >= batches:
            break
    torch.cuda.synchronize(device)
    return clips / (time.perf_counter() - start)


def main(config_path: Path, workers: list[int], batch_size: int, batches: int) -> None:
    config = PretrainConfig.model_validate(load_run_settings(config_path, []))
    device = torch.device("cuda")
    encoder_config = config.encoder.resolve(bfloat16=True)
    dataset = build_dataset(config.data, encoder_config, config.encoder.total_frames, ControlLayout())
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))[: batch_size * (batches + 2) * 4]
    subset = Subset(dataset, order.tolist())
    start = time.perf_counter()
    for index in range(16):
        subset[index]
    print(f"single process decode: {16 / (time.perf_counter() - start):.2f} clips/s", flush=True)
    encoder = JointEncoder(encoder_config, device).eval()
    for count in workers:
        loader = DataLoader(subset, batch_size=batch_size, num_workers=count, prefetch_factor=4, pin_memory=True)
        rate, kept = timed_loader(loader, batches)
        print(f"loader {count} workers: {rate:.2f} clips/s", flush=True)
    print(f"encoder alone (batch {batch_size}): {timed_encoder(encoder, kept, device):.2f} clips/s", flush=True)
    video_rate, audio_rate = timed_parts(encoder, kept, device)
    print(f"eager: video {video_rate:.2f} clips/s, audio {audio_rate:.2f} clips/s", flush=True)
    encoder.video_encoder.features = torch.compile(encoder.video_encoder.features, dynamic=False)
    encoder.audio_encoder = torch.compile(encoder.audio_encoder, dynamic=False).eval()
    start = time.perf_counter()
    video_rate, audio_rate = timed_parts(encoder, kept, device)
    print(
        f"compiled: video {video_rate:.2f} clips/s, audio {audio_rate:.2f} clips/s "
        f"(including first compile, {time.perf_counter() - start:.0f} s)",
        flush=True,
    )
    video_rate, audio_rate = timed_parts(encoder, kept, device)
    print(f"compiled warm: video {video_rate:.2f} clips/s, audio {audio_rate:.2f} clips/s", flush=True)
    loader = DataLoader(subset, batch_size=batch_size, num_workers=workers[-1], prefetch_factor=4, pin_memory=True)
    print(
        f"loader {workers[-1]} workers + encoder: {timed_pipeline(loader, encoder, batches, device):.2f} clips/s",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--workers", type=int, nargs="+", default=[4, 8, 12])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--batches", type=int, default=24)
    args = parser.parse_args()
    main(args.config, args.workers, args.batch_size, args.batches)
