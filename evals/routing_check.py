import argparse
import json
from pathlib import Path
import torch
from einops import rearrange, reduce
from torch import Tensor, nn
from torch.utils.data import DataLoader
from data.clips import build_evaluation_datasets
from data.control_types import ControlLayout
from evals.samples import resolve_checkpoint
from models.joint_encoder import JointEncoder
from models.mixture_of_states import MixtureOfStatesPredictor, sparse_routing
from training.objective import checkpoint_weights, restore_objective
from training.trainer import encode_windows
from training.training_types import PretrainConfig


class RoutingRecorder:
    def __init__(self) -> None:
        self.logits: list[Tensor] = []

    def __call__(self, module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        self.logits.append(output.detach().float())


def routing_summary(routing: Tensor) -> dict[str, object]:
    chosen = routing.argmax(dim=-1)
    layers = routing.shape[-1]
    counts = torch.stack([torch.bincount(chosen[:, layer], minlength=layers) for layer in range(chosen.shape[1])])
    shares = counts.float() / chosen.shape[0]
    probabilities = routing / routing.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    token_entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1).mean(dim=0)
    marginal = probabilities.mean(dim=0)
    marginal_entropy = -(marginal * marginal.clamp_min(1e-12).log()).sum(dim=-1)
    return {
        "tokens": int(chosen.shape[0]),
        "modal_layer": shares.argmax(dim=-1).tolist(),
        "modal_share": shares.max(dim=-1).values.tolist(),
        "shares": shares.tolist(),
        "top_weight": routing.max(dim=-1).values.mean(dim=0).tolist(),
        "token_entropy": token_entropy.tolist(),
        "marginal_entropy": marginal_entropy.tolist(),
    }


@torch.no_grad()
def main(run: Path, checkpoint: Path, clips: int, batch_size: int, workers: int) -> None:
    config = PretrainConfig.model_validate_json((run / "config.json").read_text())
    device = torch.device("cuda")
    capability = torch.cuda.get_device_capability(device)[0]
    config = config.model_copy(
        update={
            "model": config.model.model_copy(update={"attention_backend": "flex_flash" if capability == 9 else "sdpa"}),
            "data": config.data.model_copy(update={"validation_clips": clips}),
        }
    )
    encoder_config = config.encoder.resolve(bfloat16=True)
    objective = restore_objective(config, encoder_config, checkpoint_weights(checkpoint, False), device)
    predictor = objective.predictor
    assert isinstance(predictor, MixtureOfStatesPredictor)
    recorder = RoutingRecorder()
    predictor.router_logits.register_forward_hook(recorder)
    encoder = JointEncoder(encoder_config, device).eval()
    layers = len(predictor.video_blocks)
    datasets = build_evaluation_datasets(
        config.data, "validation", encoder_config, config.encoder.total_frames, ControlLayout()
    )
    summary: dict[str, object] = {}
    everything = []
    for name, dataset in datasets.items():
        recorder.logits.clear()
        for batch in DataLoader(dataset, batch_size=batch_size, num_workers=workers):
            inputs = encode_windows(
                encoder, {key: value.to(device) for key, value in batch.items()}, config.encoder.total_frames, 1
            )
            with torch.autocast(device.type, dtype=torch.bfloat16):
                objective(
                    objective.normalizer.normalize_video(inputs["video"].float()),
                    objective.normalizer.normalize_audio(inputs["audio"].float()),
                    inputs["actions"],
                    inputs["action_present"],
                )
        logits = torch.cat(
            [
                rearrange(
                    part,
                    "batch time token (video_layer audio_layer) -> (batch time token) video_layer audio_layer",
                    video_layer=layers,
                )
                for part in recorder.logits
            ]
        )
        routing = sparse_routing(logits[None], predictor.settings, False)[0].float()
        everything.append(routing)
        summary[name] = routing_summary(routing)
        print(
            f"{name}: modal layer {summary[name]['modal_layer']} share "
            f"{[round(value, 3) for value in summary[name]['modal_share']]} token entropy "
            f"{[round(value, 3) for value in summary[name]['token_entropy']]}",
            flush=True,
        )
    summary["all"] = routing_summary(torch.cat(everything))
    summary["all"]["mean_routing"] = reduce(torch.cat(everything), "token video audio -> video audio", "mean").tolist()
    print(json.dumps({key: value for key, value in summary["all"].items() if key != "shares"}, indent=1), flush=True)
    (checkpoint / "routing_check.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("checkpoint")
    parser.add_argument("--clips", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    main(args.run, resolve_checkpoint(args.run, args.checkpoint), args.clips, args.batch_size, args.workers)
