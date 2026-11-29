import argparse
import json
from pathlib import Path
import pandas
import torch
from einops import rearrange, reduce, repeat
from torch import Tensor
from torch.nn import functional as F
from data.clips import WindowDataset, key_examples
from data.control_types import ControlLayout
from data.encoded_windows import EncodedWindowDataset
from evals.action_inference import predict
from evals.eval_types import TurnAudio
from evals.samples import context_audio_variant, kept_steps, resolve_checkpoint
from evals.sound_turn import frame_features, mirrored_controls
from models.joint_encoder import JointEncoder
from training.objective import checkpoint_weights, restore_objective
from training.training_types import PretrainConfig


def candidate_controls(actions: Tensor, context_steps: int, mouse_index: int) -> dict[str, Tensor]:
    still = actions.clone()
    still[context_steps:, mouse_index] = 0.0
    return {
        "recorded": actions,
        "mirrored": mirrored_controls(actions, context_steps, mouse_index, (65, 68)),
        "no_turn": still,
    }


def main(
    run: Path,
    checkpoint: Path,
    windows: Path,
    media_id: str,
    start: float,
    probe_path: Path | None,
    n_futures: int,
    future_chunk: int,
    integration_steps: int,
    output: Path,
) -> None:
    config = PretrainConfig.model_validate_json((run / "config.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bfloat16 = config.trainer.precision == "bf16"
    encoder_config = config.encoder.resolve(bfloat16=bfloat16)
    objective = restore_objective(config, encoder_config, checkpoint_weights(checkpoint, True), device)
    encoder = JointEncoder(encoder_config, device).eval()
    table = pandas.read_parquet(windows)
    chosen = table[(table.media_id == media_id) & ((table.start - start).abs() < 0.5) & (table.label != "none")]
    window = chosen.sort_values("cue", ascending=False).iloc[0]
    dataset = WindowDataset(
        key_examples("opencs2", config.data.sources["opencs2"], [media_id]),
        [float(window.start)],
        config.data.model_copy(update={"mirror_probability": 0.0}),
        encoder_config,
        config.encoder.total_frames,
        ControlLayout(),
    )
    clips = {swap: EncodedWindowDataset(dataset, encoder, swap)[0] for swap in (False, True)}
    steps = clips[False]["video"].shape[0]
    clip = {
        name: tensor[-kept_steps(name, steps, objective.audio_history_steps) :] if tensor.dim() else tensor
        for name, tensor in clips[False].items()
    }
    swapped_audio = clips[True]["audio"][-clip["audio"].shape[0] :][None].to(device).float()
    context_steps = objective.context_steps
    layout = ControlLayout()
    mouse_index = layout.keyboard_count + len(layout.mouse_buttons)
    candidates = candidate_controls(clip["actions"].to(device).float(), context_steps, mouse_index)
    names = list(candidates)
    controls = torch.stack([candidates[name] for name in names])
    video = objective.normalizer.normalize_video(clip["video"][None].to(device).float())
    target = video[0, context_steps:]
    grid, center = config.model.spatial_grid[0], 4
    target_pooled = frame_features(target, grid, center)
    probe = None if probe_path is None else torch.load(probe_path, map_location=device, weights_only=False)["probe"]
    generator = torch.Generator(device=device).manual_seed(0)
    noise_video = torch.randn((n_futures, steps - context_steps, *video.shape[2:]), generator=generator, device=device)
    variants: tuple[TurnAudio, ...] = (
        ("true", "muted", "swapped") if config.objective.mode == "audio_visual" else ("true",)
    )
    summary: dict[str, object] = {
        "media_id": media_id,
        "start": float(window.start),
        "cue": str(window.cue),
        "context_yaw_error": float(window.context_yaw_error),
        "recorded_turn_degrees": float(-candidates["recorded"][context_steps:, mouse_index].sum() * 0.022),
    }
    if probe is not None:
        summary["truth/probe"] = torch.sigmoid(target_pooled @ probe[0].to(device) + probe[1].to(device)).tolist()
    raw_audio = clip["audio"][None].to(device).float()
    audio_features = objective.prepare_audio(objective.normalizer.normalize_audio(raw_audio)).shape[-1]
    noise_audio = torch.randn((n_futures, steps - context_steps, audio_features), generator=generator, device=device)
    for variant in variants:
        audio = context_audio_variant(objective, raw_audio, variant, swapped_audio)
        audio = objective.prepare_audio(objective.normalizer.normalize_audio(audio))
        chunks = []
        for chunk in range(0, n_futures, future_chunk):
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=bfloat16):
                part = predict(
                    objective,
                    video,
                    audio,
                    controls,
                    noise_video[chunk : chunk + future_chunk],
                    noise_audio[chunk : chunk + future_chunk],
                    integration_steps,
                )[0]
            chunks.append(rearrange(part, "(candidate future) ... -> candidate future ...", candidate=len(names)))
        predicted = rearrange(torch.cat(chunks, dim=1), "candidate future ... -> (candidate future) ...")
        predicted = predicted.float()
        pooled = frame_features(predicted, grid, center)
        for row, name in enumerate(names):
            part = predicted[row * n_futures : (row + 1) * n_futures]
            part_pooled = pooled[row * n_futures : (row + 1) * n_futures]
            prefix = f"{variant}/{name}"
            summary[f"{prefix}/error_by_step"] = reduce(
                (part - target).square(), "future time patch feature -> time", "mean"
            ).tolist()
            summary[f"{prefix}/cosine_by_step"] = reduce(
                F.cosine_similarity(
                    part_pooled, repeat(target_pooled, "time feature -> future time feature", future=n_futures), dim=-1
                ),
                "future time -> time",
                "mean",
            ).tolist()
            summary[f"{prefix}/error"] = float((part - target).square().mean())
            if probe is not None:
                summary[f"{prefix}/probe_by_step"] = reduce(
                    torch.sigmoid(part_pooled @ probe[0].to(device) + probe[1].to(device)),
                    "future time -> time",
                    "mean",
                ).tolist()
        gap = summary[f"{variant}/mirrored/error"] - summary[f"{variant}/recorded/error"]
        summary[f"{variant}/mirrored_minus_recorded"] = gap
        print(
            f"{variant}: recorded {summary[f'{variant}/recorded/error']:.4f} "
            f"mirrored {summary[f'{variant}/mirrored/error']:.4f} no_turn {summary[f'{variant}/no_turn/error']:.4f}",
            flush=True,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=1))
    print(f"saved {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("checkpoint")
    parser.add_argument("windows", type=Path)
    parser.add_argument("media_id")
    parser.add_argument("start", type=float)
    parser.add_argument("output", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--n-futures", type=int, default=8)
    parser.add_argument("--future-chunk", type=int, default=16)
    parser.add_argument("--integration-steps", type=int, default=8)
    args = parser.parse_args()
    main(
        args.run,
        resolve_checkpoint(args.run, args.checkpoint),
        args.windows,
        args.media_id,
        args.start,
        args.probe,
        args.n_futures,
        args.future_chunk,
        args.integration_steps,
        args.output,
    )
