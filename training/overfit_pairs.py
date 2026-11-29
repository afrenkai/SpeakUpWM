import argparse
import json
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor
from evals.samples import context_audio_variant, rollout
from training.objective import checkpoint_weights, restore_objective
from training.training_types import PretrainConfig


def build(source: Path, output: Path, pairs: int, context_steps: int) -> None:
    with safe_open(str(source), "pt") as handle:
        present = handle.get_slice("action_present")[:].long()
        rows = torch.nonzero(present == 1).flatten()[: 2 * pairs]
        assert rows.numel() == 2 * pairs, f"need {2 * pairs} clips with actions in {source}"
        clips = {
            name: handle.get_slice(name)[rows.tolist()] for name in ("video", "audio", "actions", "action_present")
        }
    first, second = torch.arange(0, 2 * pairs, 2), torch.arange(1, 2 * pairs, 2)
    paired = {
        "video": torch.cat(
            (
                clips["video"][first],
                torch.cat((clips["video"][first, :context_steps], clips["video"][second, context_steps:]), dim=1),
            )
        ),
        "audio": torch.cat((clips["audio"][first], clips["audio"][second])),
        "actions": torch.cat((clips["actions"][first], clips["actions"][first])),
        "action_present": torch.cat((clips["action_present"][first], clips["action_present"][first])),
    }
    output.mkdir(parents=True, exist_ok=True)
    save_file(
        {name: tensor.contiguous() for name, tensor in paired.items()}, str(output / "shard_00000000.safetensors")
    )
    print(f"wrote {2 * pairs} clips to {output}", flush=True)


def errors(prediction: Tensor, targets: Tensor) -> Tensor:
    return (prediction[:, None] - targets[None]).square().mean(dim=(2, 3, 4))


@torch.no_grad()
def check(run: Path, checkpoint: Path, cache: Path, output: Path) -> None:
    config = PretrainConfig.model_validate_json((run / "config.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder_config = config.encoder.resolve(bfloat16=config.trainer.precision == "bf16")
    objective = restore_objective(config, encoder_config, checkpoint_weights(checkpoint, False), device)
    with safe_open(str(cache / "shard_00000000.safetensors"), "pt") as handle:
        batch = {name: handle.get_slice(name)[:].to(device) for name in ("video", "audio", "actions", "action_present")}
    batch = {
        **batch,
        "video": batch["video"].float(),
        "audio": batch["audio"].float(),
        "actions": batch["actions"].float(),
    }
    batch = {**batch, "action_present": batch["action_present"].long()}
    pairs = batch["video"].shape[0] // 2
    partner = torch.cat((torch.arange(pairs, 2 * pairs), torch.arange(pairs)))
    summary: dict[str, float] = {}
    for variant in ("true", "muted"):
        audio = context_audio_variant(objective, batch["audio"], variant, None)
        result = rollout(objective, {**batch, "audio": audio}, 8, 0)
        distances = errors(result["predicted_video"].float(), result["true_video"].float())
        own = distances.diagonal()
        other = distances[torch.arange(2 * pairs), partner]
        summary[f"{variant}/own_error"] = own.mean().item()
        summary[f"{variant}/partner_error"] = other.mean().item()
        summary[f"{variant}/own_closer"] = (own < other).float().mean().item()
    for name, value in summary.items():
        print(f"{name}: {value:.4f}", flush=True)
    output.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    building = commands.add_parser("build")
    building.add_argument("source", type=Path)
    building.add_argument("output", type=Path)
    building.add_argument("--pairs", type=int, default=4)
    building.add_argument("--context-steps", type=int, default=36)
    checking = commands.add_parser("check")
    checking.add_argument("run", type=Path)
    checking.add_argument("checkpoint", type=Path)
    checking.add_argument("cache", type=Path)
    checking.add_argument("output", type=Path)
    args = parser.parse_args()
    match args.command:
        case "build":
            build(args.source, args.output, args.pairs, args.context_steps)
        case "check":
            check(args.run, args.checkpoint, args.cache, args.output)
