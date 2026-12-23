import argparse
import os
import time
from pathlib import Path
import torch
from einops import rearrange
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
from SpeakUp.configs.stage_1.stage_1_schema import OptimizerConfig, PretrainConfig
from SpeakUp.models.speakup import SpeakUp
from SpeakUp.models.world_model import Block
from SpeakUp.stage1.clips import build_evaluation_datasets, build_training_dataset


class WindowBuffer:
    """Mix paired video and audio windows across successive training batches"""

    def __init__(self, capacity: int, seed: int) -> None:
        """
        Set seed for the shuffler

        @param: capacity - Number of windows to accumulate before removing draws. (int)
        @param: seed - Seed for the shared shuffle order. (int)

        Returns:
            None
        """
        self.capacity = capacity
        self.generator = torch.Generator().manual_seed(seed)
        self.stored: dict[str, Tensor] = {}

    def exchange(self, windows: dict[str, Tensor], count: int) -> dict[str, Tensor]:
        """
        Draw a batch with the same shuffle order for every tensor. While the buffer fills, sampled windows stay available for later draws. Once it starts a call at capacity, only the unsampled windows carry over.

        @param: windows - New tensors sharing a leading window axis. (dict[str, Tensor])
        @param: count - Number of windows to draw. (int)

        Returns:
            dict[str, Tensor] - Aligned tensors selected with the same permutation.
        """
        warming = not self.stored or len(self.stored["video"]) < self.capacity
        if self.stored:
            windows = {name: torch.cat((self.stored[name], values)) for name, values in windows.items()}
        self.stored = windows
        video = windows["video"]
        order = torch.randperm(len(video), generator=self.generator).to(video.device)
        output = {name: tensor[order[:count]] for name, tensor in self.stored.items()}
        if not warming:
            self.stored = {name: tensor[order[count:]] for name, tensor in self.stored.items()}
        return output


class TrainingCallback(TrainerCallback):

    def __init__(
        self, model: nn.Module, averaged: AveragedModel | None, milestone_steps: int | None, device: torch.device
    ) -> None:
        """
        Track the model and its moving average.

        @param: model - Live training model. (nn.Module)
        @param: averaged - Optional moving-average copy. (AveragedModel | None)
        @param: milestone_steps - Interval between milestone copies, or None to disable them. (int | None)
        @param: device - Device for training statistics. (torch.device)

        Returns:
            None
        """
        self.model, self.averaged, self.milestone_steps = model, averaged, milestone_steps
        self.skipped = torch.zeros((), dtype=torch.int64, device=device)

    def on_pre_optimizer_step(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **settings: object
    ) -> None:
        """
        Zero gradients if the norm isn't finite

        @param: args - Trainer arguments. (TrainingArguments)
        @param: state - Current training progress. (TrainerState)
        @param: control - Trainer callback control flags. (TrainerControl)
        @param: settings - Additional objects supplied by the trainer. (object)

        Returns:
            None - Gradient changes apply to the pending optimizer step.
        """
        gradients = [parameter.grad for parameter in self.model.parameters() if parameter.grad is not None]
        finite = torch.isfinite(torch.stack(torch._foreach_norm(gradients)).float().sum())
        for gradient in gradients:
            gradient.masked_fill_(~finite, 0.0)
        self.skipped += (~finite).long()

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **settings: object
    ) -> None:
        """
        Update the moving average

        @param: args - Trainer arguments. (TrainingArguments)
        @param: state - Progress after the optimizer step. (TrainerState)
        @param: control - Trainer callback control flags. (TrainerControl)
        @param: settings - Additional objects supplied by the trainer. (object)

        Returns:
            None - The callback updates the averaged weights when enabled.
        """
        if self.averaged is not None:
            self.averaged.update_parameters(self.model)

    def on_save(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **settings: object
    ) -> None:
        """
        Save averaged weights and milestone

        @param: args - Trainer arguments including the output directory. (TrainingArguments)
        @param: state - Progress identifying the checkpoint step. (TrainerState)
        @param: control - Trainer callback control flags. (TrainerControl)
        @param: settings - Additional objects supplied by the trainer. (object)

        Returns:
            None - Extra checkpoint files are written only when configured.
        """
        if self.averaged is None or not state.is_world_process_zero:
            return
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        torch.save(self.averaged.state_dict(), checkpoint / "ema.pt")
        if self.milestone_steps is None or state.global_step % self.milestone_steps:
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
        milestone_steps: int | None,
        **settings: object,
    ) -> None:
        """
        Set up the encoder, buffer and callbacks.

        @param: arguments - Positional arguments forwarded to Trainer. (object)
        @param: window_stride - Frames between consecutive window starts. (int)
        @param: buffer - Shuffle buffer shared across training batches. (WindowBuffer)
        @param: averaged - Optional moving-average model. (AveragedModel | None)
        @param: milestone_steps - Interval between milestone checkpoints. (int | None)
        @param: settings - Remaining keyword arguments forwarded to Trainer. (object)

        Returns:
            None
        """
        super().__init__(*arguments, **settings)
        self.encoder, self.buffer = self.model.encoder, buffer
        self.window_stride = window_stride
        self.loss_history: dict[bool, dict[str, list[Tensor]]] = {True: {}, False: {}}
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
        """
        Encode the video once and skip padded windows.

        Overlapping windows share encoded image patches. Audio gets split before encoding because each
        window has its own cutoff between observed and future samples.

        @param: model - Predictor being optimized. (nn.Module)
        @param: inputs - Decoded segments and optional valid window counts. (dict[str, Tensor])
        @param: return_outputs - Trainer compatibility flag, unused here. (bool)
        @param: num_items_in_batch - Optional trainer batch count, unused here. (Tensor | int | None)

        Returns:
            Tensor - Combined audio and video loss for the selected windows.
        """
        with torch.no_grad(), torch.autocast(self.args.device.type, dtype=torch.bfloat16, enabled=self.args.bf16):
            config = self.encoder.config
            frames, stride, samples = config.total_frames, self.window_stride, config.samples_per_frame
            video = self.encoder.encode_video(inputs["frames"]).unfold(1, frames, stride)
            audio = inputs["waveform"].unfold(-1, frames * samples, stride * samples)
            batch, count = video.shape[:2]
            video = rearrange(video, "batch window patch feature time -> (window batch) time patch feature")
            audio = rearrange(audio, "batch channel window sample -> (window batch) channel sample")
            if "windows" in inputs:
                # The window-major mask must match the flattened (window, batch) order above.
                valid = (torch.arange(count, device=video.device)[:, None] < inputs["windows"]).flatten()
                video, audio = video[valid], audio[valid]
            windows = {"video": video.bfloat16(), "audio": self.encoder.encode_audio(audio).bfloat16()}
            if model.training:
                windows = self.buffer.exchange(windows, batch * count)
            video, audio = self.model.normalizer(**windows)
        outputs = model(video, audio)
        history = self.loss_history[model.training]
        for name, value in outputs.items():
            if name != "loss":
                history.setdefault(name, []).append(value.detach().float())
        return outputs["loss"]

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """
        Log per-modality losses and training stats.

        @param: logs - Metrics to augment with training statistics. (dict[str, float])
        @param: start_time - Optional timestamp for the trainer's runtime accounting. (float | None)

        Returns:
            None - The trainer receives the augmented metrics.
        """
        eval_keys = (key for key in logs if key.startswith("eval") and key.endswith("_loss"))
        loss_key = "loss" if "loss" in logs else next(eval_keys, None)
        if loss_key:
            prefix = loss_key.removesuffix("loss")
            metrics = self.loss_history[loss_key == "loss"]
            logs.update({prefix + name: torch.stack(values).mean().item() for name, values in metrics.items()})
            metrics.clear()
        if loss_key == "loss":
            parameters = [parameter.detach() for parameter in self.model.parameters()]
            assert torch.isfinite(torch.stack(torch._foreach_norm(parameters)).sum()), "non-finite parameters"
            now, step = time.perf_counter(), self.state.global_step
            clips = (step - self.last_log[1]) * self.args.train_batch_size * self.args.gradient_accumulation_steps
            logs |= {
                "nonfinite_steps": int(self.callback.skipped.item()),
                "clips_per_second": clips * self.args.world_size / max(now - self.last_log[0], 1e-6),
                "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0,
            }
            self.last_log = (now, step)
        super().log(logs, start_time)

    def evaluate(self, *arguments: object, **settings: object) -> dict[str, float]:
        """
        Restart the evaluation seed sequence.

        @param: arguments - Positional arguments passed to the trainer's evaluation loop. (object)
        @param: settings - Evaluation overrides passed to the trainer. (object)

        Returns:
            dict[str, float] - Metrics reported by the evaluation loop.
        """
        self.evaluation_batches = 0
        return super().evaluate(*arguments, **settings)

    def prediction_step(
        self,
        model: nn.Module,
        inputs: dict[str, Tensor],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ) -> tuple[Tensor, None, None]:
        """
        Seed validation noise by batch number and restore the training RNG state afterward.

        @param: model - Model under evaluation. (nn.Module)
        @param: inputs - Decoded validation batch. (dict[str, Tensor])
        @param: prediction_loss_only - Trainer flag accepted for compatibility, only loss is computed.
            (bool)
        @param: ignore_keys - Unused prediction keys supplied by the trainer. (list[str] | None)

        Returns:
            tuple[Tensor, None, None] - Detached loss followed by None placeholders for predictions and
            labels.
        """
        inputs = {name: tensor.to(self.args.device) for name, tensor in inputs.items()}
        devices = [self.args.device.index or 0] if self.args.device.type == "cuda" else []
        with torch.no_grad(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.evaluation_batches)
            self.evaluation_batches += 1
            loss = self.compute_loss(model, inputs)
        return loss.detach(), None, None


def build_optimizer(objective: nn.Module, config: OptimizerConfig) -> Optimizer:
    """
    Use AdamW or split the weights between Dion3 and AdamW.

    @param: objective - Module whose trainable parameters will be updated. (nn.Module)
    @param: config - Optimizer choice, learning rate and weight decay. (OptimizerConfig)

    Returns:
        Optimizer - Optimizer with parameter groups for the selected update rule.
    """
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
    chosen = set(matrices)
    remaining = [parameter for parameter in trainable if parameter not in chosen]
    groups = [{"params": matrices, "algorithm": "dion3"}, {"params": remaining, "algorithm": "adamw"}]
    return Dion3(groups, lr=config.learning_rate, weight_decay=config.weight_decay, adjust_lr="rms_norm")


def build_schedule(optimizer: Optimizer, config: OptimizerConfig, total_steps: int) -> LambdaLR:
    """
    Cosine or warmup-stable-decay schedule.

    @param: optimizer - Optimizer whose rates will be adjusted. (Optimizer)
    @param: config - Warmup, schedule and final rate settings. (OptimizerConfig)
    @param: total_steps - Number of optimizer updates in the run. (int)

    Returns:
        LambdaLR - Learning-rate scheduler advanced once per update.
    """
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
    """
    Resume the latest checkpoint if one exists.

    @param: config - Validated pretraining settings, including output and resume paths. (PretrainConfig)

    Returns:
        None - The trainer writes checkpoints to the configured output directory.
    """
    trainer_config, data = config.trainer, config.data
    windows = data.windows_per_segment(config.encoder)
    per_step = trainer_config.batch_size * windows * int(os.environ.get("WORLD_SIZE", "1"))
    assert trainer_config.global_batch % per_step == 0, f"global batch {trainer_config.global_batch} vs {per_step}"
    output = Path(trainer_config.output)
    if trainer_config.wandb_mode != "disabled":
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
    if arguments.process_index == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.json").write_text(config.model_dump_json(indent=2))
    resume = get_last_checkpoint(str(output))
    encoder_config = config.encoder.model_copy(update={"bfloat16": arguments.bf16})
    dataset = build_training_dataset(data, encoder_config)
    validation = build_evaluation_datasets(data, "validation", encoder_config) if data.validation_clips else None

    torch.manual_seed(data.seed)
    objective = SpeakUp.from_config(config.model_copy(update={"encoder": encoder_config}))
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
