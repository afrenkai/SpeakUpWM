import argparse
import json
from collections import defaultdict
from pathlib import Path
import torch
from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor
from torch.utils.data import DataLoader
from stage2.data.latents import LatentCacheDataset
from utils.hub import SpeakUpModel


@jaxtyped(typechecker=beartype)
def ensemble_crps(
    forecasts: Float[Tensor, "batch draw *latent_dims"],
    recorded: Float[Tensor, "batch *latent_dims"],  # noqa: F821
) -> Float[Tensor, ""]:
    draws = forecasts.shape[1]
    observed_error = (forecasts - recorded[:, None]).abs().mean(dim=1)
    # Sorted ranks give the pairwise spread term without comparing every pair.
    ranks = torch.arange(1, draws + 1, device=forecasts.device, dtype=forecasts.dtype)
    weights = 2 * ranks - draws - 1
    sorted_draws = forecasts.sort(dim=1).values.movedim(1, -1)
    spread = (sorted_draws * weights).sum(dim=-1) / draws**2
    return (observed_error - spread).mean()


@torch.no_grad()
def evaluate_errors(repository: str, caches: list[Path], output: Path, clips: int, futures: int, steps: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpeakUpModel.from_pretrained(repository).speakup.to(device)
    context = model.context_steps
    summary = {}
    for cache in caches:
        totals: dict[str, list[Tensor]] = defaultdict(list)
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
                recorded = full[:, context:]
                persistence = full[:, context - 1 : context]
                totals[f"{name}_crps"].append(ensemble_crps(predicted, recorded))
                totals[f"{name}_copy_mae"].append((persistence - recorded).abs().mean())
                flow_metric = f"{name}_flow_loss"
                totals[flow_metric].append(losses[flow_metric])
        means = {name: torch.stack(values).mean().item() for name, values in totals.items()}
        for name in ("video", "audio"):
            means[f"{name}_crps_vs_copy"] = means[f"{name}_crps"] / means[f"{name}_copy_mae"]
        summary[cache.name] = means
    report = json.dumps(summary, indent=1)
    output.write_text(report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure forecast errors against recorded continuations.")
    parser.add_argument("caches", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="afrenkai/speakup")
    parser.add_argument("--clips", type=int, default=256)
    parser.add_argument("--futures", type=int, default=8)
    parser.add_argument("--steps", type=int, default=16)
    args = parser.parse_args()
    evaluate_errors(args.model, args.caches, args.output, args.clips, args.futures, args.steps)
