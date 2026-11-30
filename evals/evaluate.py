import argparse
import json
from pathlib import Path
import torch
from torch import Tensor
from torch.utils.data import DataLoader
from data.latents import LatentCacheDataset
from utils.hub import SpeakUpModel


@torch.no_grad()
def main(repository: str, caches: list[Path], output: Path, clips: int, futures: int, steps: int) -> None:
    """Score generated futures and the last-context-step baseline for each cache.

    Evaluate video and the two semantic audio channels in normalized space.
    Write flow loss, CRPS, baseline error, and their CRPS-to-baseline ratio.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpeakUpModel.from_pretrained(repository).speakup.to(device)
    context = model.context_steps
    summary = {}
    for cache in caches:
        totals: dict[str, list[Tensor]] = {}
        for index, batch in enumerate(DataLoader(LatentCacheDataset(cache, clips), batch_size=4)):
            video, audio = model.normalize(batch["video"].to(device), batch["audio"].to(device))
            with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
                torch.manual_seed(index)
                losses = model(video, audio)
            predicted_video, predicted_audio = model.generate(
                video[:, :context], audio[:, :context], futures, steps, index
            )
            stereo = slice(0, 2 * audio.shape[-1] // model.channels)
            for name, predicted, full in (
                ("video", predicted_video, video),
                ("audio", predicted_audio[..., stereo], audio[..., stereo]),
            ):
                truth, persistence = full[:, context:], full[:, context - 1 : context].expand_as(full[:, context:])
                skill = (predicted - truth[:, None]).abs().mean(dim=1)
                # Sorted ranks give the CRPS pairwise spread term without comparing every pair.
                ranks = torch.arange(1, futures + 1, device=device, dtype=predicted.dtype)
                weights = (2 * ranks - futures - 1).view(1, futures, *([1] * (predicted.dim() - 2)))
                spread = (weights * predicted.sort(dim=1).values).sum(dim=1) / futures**2
                totals.setdefault(f"{name}_crps", []).append((skill - spread).mean())
                totals.setdefault(f"{name}_copy_mae", []).append((persistence - truth).abs().mean())
                totals.setdefault(f"{name}_flow_loss", []).append(losses[f"{name}_flow_loss"])
        means = {name: torch.stack(values).mean().item() for name, values in totals.items()}
        for name in ("video", "audio"):
            means[f"{name}_crps_vs_copy"] = means[f"{name}_crps"] / means[f"{name}_copy_mae"]
        summary[cache.name] = means
    output.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("caches", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="afrenkai/speakup")
    parser.add_argument("--clips", type=int, default=256)
    parser.add_argument("--futures", type=int, default=8)
    parser.add_argument("--steps", type=int, default=16)
    args = parser.parse_args()
    main(args.model, args.caches, args.output, args.clips, args.futures, args.steps)
