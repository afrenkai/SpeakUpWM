import argparse
import os
import time
from pathlib import Path
import torch
from gram_newton_schulz_ampere import Dion3
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from transformers import (
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    get_cosine_with_min_lr_schedule_with_warmup,
    get_wsd_schedule,
)
from transformers.trainer_utils import get_last_checkpoint
from SpeakUp.configs.loading import load_run_settings
from SpeakUp.configs.schema import OptimizerConfig, PretrainConfig
from SpeakUp.models.speakup import SpeakUp
from SpeakUp.models.world_model import Block
from SpeakUp.stage1.clips import build_evaluation_datasets, build_training_dataset


class WindowBuffer:
    def __init__(self, capacity: int, seed: int) -> None:
        self.capacity = capacity
        self.generator = torch.Generator().manual_seed(seed)
        self.stored: dict[str, Tensor] = {}

    def exchange(self, windows: dict[str, Tensor], count: int) -> dict[str, Tensor]:
        warming = not self.stored or self.stored["video"].shape[0] < self.capacity
        self.stored = (
            windows if not self.stored else {name: torch.cat((self.stored[name], windows[name])) for name in windows}
        )
        order = torch.randperm(self.stored["video"].shape[0], generator=self.generator).to(
            next(iter(windows.values())).device
        )
        output = {name: tensor[order[:count]] for name, tensor in self.stored.items()}
        if not warming:
            self.stored = {name: tensor[order[count:]] for name, tensor in self.stored.items()}
        return output


class TrainingCallback(TrainerCallback):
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
        for name in ("model.safetensors", "ema.pt"):
            (milestone / name).unlink(missing_ok=True)
            os.link(checkpoint / name, milestone / name)


class WorldModelTrainer(Trainer):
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
        with torch.no_grad(), torch.autocast(self.args.device.type, dtype=torch.bfloat16, enabled=self.args.bf16):
            frames, step = self.window_frames, self.encoder.config.sample_rate // self.encoder.config.video_rate
            offsets = range(0, inputs["frames"].shape[1] - frames + 1, self.window_stride)
            video = self.encoder.encode_video(inputs["frames"])
            waveform = inputs["waveform"]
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
        with torch.no_grad(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.evaluation_batches)
            self.evaluation_batches += 1
            loss = self.compute_loss(model, inputs)
        return loss.detach(), None, None


def build_optimizer(objective: nn.Module, config: OptimizerConfig) -> Optimizer:
    trainable = [parameter for parameter in objective.parameters() if parameter.requires_grad]
    if config.name == "adamw":
        return torch.optim.AdamW(trainable, lr=config.learning_rate, weight_decay=config.weight_decay)
    matrices = [
        parameter
        for module in objective.modules()
        if isinstance(module, Block)
        for parameter in module.parameters()
        if parameter.ndim == 2 and parameter.requires_grad
    ]
    chosen = {id(parameter) for parameter in matrices}
    remaining = [parameter for parameter in trainable if id(parameter) not in chosen]
    groups = [{"params": matrices, "algorithm": "dion3"}, {"params": remaining, "algorithm": "adamw"}]
    return Dion3(groups, lr=config.learning_rate, weight_decay=config.weight_decay, adjust_lr="rms_norm")


def build_schedule(optimizer: Optimizer, config: OptimizerConfig, total_steps: int) -> LambdaLR:
    match config.schedule:
        case "cosine":
            return get_cosine_with_min_lr_schedule_with_warmup(
                optimizer, config.warmup_steps, total_steps, min_lr_rate=config.final_learning_rate_fraction
            )
        case "wsd":
            return get_wsd_schedule(
                optimizer,
                config.warmup_steps,
                round(config.decay_fraction * total_steps),
                num_training_steps=total_steps,
                min_lr_ratio=config.final_learning_rate_fraction,
            )


def main(config: PretrainConfig) -> None:
    trainer_config, data = config.trainer, config.data
    windows = (data.segment_frames - config.encoder.total_frames) // data.window_stride + 1
    per_step = trainer_config.batch_size * windows * int(os.environ.get("WORLD_SIZE", "1"))
    assert trainer_config.global_batch % per_step == 0, f"global batch {trainer_config.global_batch} vs {per_step}"
    output = Path(trainer_config.output)
    os.environ.setdefault("WANDB_PROJECT", trainer_config.wandb_project)
    os.environ.setdefault("WANDB_MODE", trainer_config.wandb_mode)
    os.environ.setdefault("WANDB_DIR", trainer_config.output)
    os.environ.setdefault("WANDB_RUN_ID", output.name)
    os.environ.setdefault("WANDB_RESUME", "allow")
    arguments = TrainingArguments(
        output_dir=trainer_config.output,
        run_name=output.name,
        per_device_train_batch_size=trainer_config.batch_size,
        per_device_eval_batch_size=trainer_config.batch_size,
        gradient_accumulation_steps=trainer_config.global_batch // per_step,
        max_steps=trainer_config.max_steps,
        max_grad_norm=config.optimizer.gradient_clip,
        logging_nan_inf_filter=False,
        bf16=trainer_config.precision == "bf16",
        use_cpu=trainer_config.device == "cpu",
        logging_steps=trainer_config.log_every,
        save_strategy="steps",
        save_steps=trainer_config.checkpoint_steps,
        save_total_limit=trainer_config.checkpoint_limit,
        eval_strategy="steps" if data.validation_clips else "no",
        eval_steps=trainer_config.eval_steps,
        report_to=[] if trainer_config.wandb_mode == "disabled" else ["wandb"],
        dataloader_num_workers=data.workers,
        dataloader_prefetch_factor=4 if data.workers else None,
        dataloader_multiprocessing_context="forkserver" if data.workers else None,
        dataloader_drop_last=True,
        remove_unused_columns=False,
        ddp_find_unused_parameters=True,
        seed=data.seed,
    )
    output.mkdir(parents=True, exist_ok=True)
    if arguments.process_index == 0:
        (output / "config.json").write_text(config.model_dump_json(indent=2))
    resume = get_last_checkpoint(str(output))
    encoder_config = config.encoder.model_copy(update={"bfloat16": arguments.bf16})
    dataset = build_training_dataset(data, encoder_config)
    validation = build_evaluation_datasets(data, "validation", encoder_config) if data.validation_clips else None

    torch.manual_seed(data.seed)
    objective = SpeakUp(encoder_config.model_dump(), config.model.model_dump(), config.objective.model_dump())
    objective.normalizer.load_state_dict(torch.load(trainer_config.normalizer_from, weights_only=True))
    objective.to(arguments.device)
    objective.predictor.activation_checkpointing = trainer_config.activation_checkpointing
    if trainer_config.compile:
        for block in objective.modules():
            if isinstance(block, Block):
                block.compile(dynamic=False)

    optimizer = build_optimizer(objective, config.optimizer)
    schedule = build_schedule(optimizer, config.optimizer, trainer_config.max_steps)
    averaged = None
    # Only the main process keeps and saves the exponential moving average.
    if arguments.process_index == 0:
        averaged = AveragedModel(
            objective, multi_avg_fn=get_ema_multi_avg_fn(trainer_config.ema_decay), use_buffers=True
        )
        if resume is not None:
            averaged.load_state_dict(torch.load(Path(resume) / "ema.pt", map_location="cpu", weights_only=False))
    if trainer_config.compile_encoders:
        objective.encoder.encode_video = torch.compile(objective.encoder.encode_video, dynamic=False)
        objective.encoder.audio_model = torch.compile(objective.encoder.audio_model, dynamic=False)
    trainer = WorldModelTrainer(
        model=objective,
        args=arguments,
        train_dataset=dataset,
        eval_dataset=validation,
        optimizers=(optimizer, schedule),
        window_stride=data.window_stride,
        buffer=WindowBuffer(data.shuffle_windows, data.seed + arguments.process_index),
        averaged=averaged,
        milestone_steps=trainer_config.milestone_steps,
    )
    trainer.train(resume_from_checkpoint=resume)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    main(PretrainConfig.model_validate(load_run_settings(args.config, args.overrides)))
