import os
import time
from pathlib import Path
import torch
from torch import Tensor, nn
from torch.optim.swa_utils import AveragedModel
from transformers import Trainer, TrainerCallback, TrainerControl, TrainerState, TrainingArguments
from training.window_buffer import WindowBuffer


class TrainingCallback(TrainerCallback):
    """Zero nonfinite gradients and maintain the exponential moving average."""

    def __init__(
        self, model: nn.Module, averaged: AveragedModel | None, milestone_steps: int, device: torch.device
    ) -> None:
        self.model, self.averaged, self.milestone_steps = model, averaged, milestone_steps
        self.skipped = torch.zeros((), dtype=torch.int64, device=device)

    def on_pre_optimizer_step(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **settings: object
    ) -> None:
        gradients = [parameter.grad for parameter in self.model.parameters() if parameter.grad is not None]
        finite = torch.isfinite(torch.stack(torch._foreach_norm(gradients)).float().sum())
        for gradient in gradients:
            gradient.masked_fill_(~finite, 0.0)
        self.skipped += (~finite).long()

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **settings: object
    ) -> None:
        if self.averaged is not None:
            self.averaged.update_parameters(self.model)

    def on_save(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **settings: object
    ) -> None:
        if self.averaged is None:
            return
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        torch.save(self.averaged.state_dict(), checkpoint / "ema.pt")
        if state.global_step % self.milestone_steps:
            return
        milestone = Path(args.output_dir) / "milestones" / f"step-{state.global_step}"
        milestone.mkdir(parents=True, exist_ok=True)
        # Hard links retain milestone weights after checkpoint rotation without copying them.
        for name in ("model.safetensors", "ema.pt"):
            (milestone / name).unlink(missing_ok=True)
            os.link(checkpoint / name, milestone / name)


class WorldModelTrainer(Trainer):
    """Encode clips and segments before training on their latent windows."""

    def __init__(
        self,
        *arguments: object,
        window_stride: int,
        buffer: WindowBuffer,
        averaged: AveragedModel | None,
        milestone_steps: int,
        **settings: object,
    ) -> None:
        super().__init__(*arguments, **settings)
        self.encoder, self.buffer = self.model.encoder, buffer
        self.window_frames, self.window_stride = self.encoder.config.total_frames, window_stride
        self.running: dict[bool, dict[str, list[Tensor]]] = {True: {}, False: {}}
        self.last_log = (time.perf_counter(), 0)
        self.evaluation_batches = 0
        self.callback = TrainingCallback(self.model, averaged, milestone_steps, self.args.device)
        self.add_callback(self.callback)

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Tensor],
        return_outputs: bool = False,
        num_items_in_batch: Tensor | int | None = None,
    ) -> Tensor:
        """Compute flow loss from decoded frames and waveforms.

        Exclude padded windows when the batch provides valid window counts.
        Shuffle the encoded windows across batches during training.
        """
        with torch.no_grad(), torch.autocast(self.args.device.type, dtype=torch.bfloat16, enabled=self.args.bf16):
            frames, step = self.window_frames, self.encoder.config.sample_rate // self.encoder.config.video_rate
            offsets = range(0, inputs["frames"].shape[1] - frames + 1, self.window_stride)
            video = self.encoder.encode_video(inputs["frames"])
            waveform = inputs["waveform"]
            # Reuse frame features across windows. Audio needs each window's own context boundary.
            windows = {
                "video": torch.cat([video[:, offset : offset + frames] for offset in offsets]).to(torch.bfloat16),
                "audio": self.encoder.encode_audio(
                    torch.cat([waveform[..., offset * step : (offset + frames) * step] for offset in offsets])
                ).to(torch.bfloat16),
            }
            if "windows" in inputs:
                valid = torch.cat([inputs["windows"] > position for position in range(len(offsets))])
                windows = {name: tensor[valid] for name, tensor in windows.items()}
            inputs = windows
            if model.training:
                inputs = self.buffer.exchange(inputs, len(offsets) * video.shape[0])
            video, audio = self.model.normalize(inputs["video"], inputs["audio"])
        outputs = model(video, audio)
        running = self.running[model.training]
        for name, value in outputs.items():
            if name != "loss":
                running.setdefault(name, []).append(value.detach().float())
        return outputs["loss"]

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        if "loss" in logs:
            parameters = [parameter.detach() for parameter in self.model.parameters()]
            assert torch.isfinite(torch.stack(torch._foreach_norm(parameters)).sum()), "non-finite parameters"
            now, step = time.perf_counter(), self.state.global_step
            clips = (step - self.last_log[1]) * self.args.train_batch_size * self.args.gradient_accumulation_steps
            logs |= {name: torch.stack(items).mean().item() for name, items in self.running[True].items()} | {
                "nonfinite_steps": int(self.callback.skipped.item()),
                "clips_per_second": clips * self.args.world_size / max(now - self.last_log[0], 1e-6),
                "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0,
            }
            self.last_log = (now, step)
            self.running[True] = {}
        prefix = next(
            (name.removesuffix("loss") for name in logs if name.startswith("eval") and name.endswith("_loss")), None
        )
        if prefix is not None:
            logs |= {f"{prefix}{name}": torch.stack(items).mean().item() for name, items in self.running[False].items()}
            self.running[False] = {}
        super().log(logs, start_time)

    def evaluate(self, *arguments: object, **settings: object) -> dict[str, float]:
        self.evaluation_batches = 0
        return super().evaluate(*arguments, **settings)

    def prediction_step(
        self,
        model: nn.Module,
        inputs: dict[str, Tensor],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ) -> tuple[Tensor, None, None]:
        inputs = {name: tensor.to(self.args.device) for name, tensor in inputs.items()}
        devices = [self.args.device.index or 0] if self.args.device.type == "cuda" else []
        # Use repeatable flow noise for evaluation without advancing the training random state.
        with torch.no_grad(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.evaluation_batches)
            self.evaluation_batches += 1
            loss = self.compute_loss(model, inputs)
        return loss.detach(), None, None
