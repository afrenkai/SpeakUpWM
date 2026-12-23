"""Fine-tune the predictor on recorded controls and alternative views of the same scene."""

import argparse
import os
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from safetensors.torch import save_file, save_model
from torch import Tensor, nn
from torch.compiler import config as compiler_config
from torch.utils.data import ConcatDataset, Dataset
from transformers import Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint
from SpeakUp.configs.loading import load_run_settings
from SpeakUp.configs.stage_1.stage_1_schema import PretrainConfig
from SpeakUp.configs.stage_2.stage_2_schema import FineTuneConfig, StageTwoConfig
from SpeakUp.models.speakup import SpeakUp
from SpeakUp.stage2.data.sources import StageTwoSource
from SpeakUp.stage2.models.acwm import ActionConditionedTraining, LowRankProjection


def flatten_branches(rows: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """
    Stack views and keep the row indices of each triplet.

    For a batch with one ordinary clip, a three-way turn and another clip, the five output rows contain
    one triplet at indices 1, 2 and 3. Only those rows enter the ranking loss.

    @param: rows - Samples with one or three branches. (list[dict[str, Tensor]])

    Returns:
        dict[str, Tensor] - Flattened batch and row indices for complete turn triplets.
    """
    counts = torch.tensor([len(row["actions"]) for row in rows])
    starts = (counts.cumsum(0) - counts)[counts == 3]
    batch = {key: torch.cat([row[key] for row in rows]) for key in ("frames", "waveform", "actions")}
    batch["triplets"] = starts[:, None] + torch.arange(3)
    return batch


class StreamingTrainer(Trainer):
    """Encode raw clips during training and keep related turns together for the ranking loss."""

    context_audio_dropout: float

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Tensor],
        return_outputs: bool = False,
        num_items_in_batch: Tensor | int | None = None,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        """
        Compute the forecast loss and any turn-ranking term from a batch of raw clips.

        Draw one audio dropout decision per opening. Otherwise the ranker could distinguish branches by
        which one was muted before the turn.

        @param: model - Action-conditioned training module. (nn.Module)
        @param: inputs - Flattened clips, controls and triplet indices. (dict[str, Tensor])
        @param: return_outputs - Include individual loss components in the result. (bool)
        @param: num_items_in_batch - Optional batch count supplied by the trainer. (Tensor | int | None)

        Returns:
            Tensor | tuple[Tensor, dict[str, Tensor]] - Scalar loss, paired with the output mapping when
            requested.
        """
        with torch.no_grad():
            video, audio = self.model.encoder.encode_latents(inputs["frames"], inputs["waveform"])
            video, audio = self.model.normalizer(video, audio)
            if model.training and self.context_audio_dropout:
                keep = torch.rand(audio.shape[0], 1, 1, device=audio.device) >= self.context_audio_dropout
                siblings = inputs["triplets"]
                keep[siblings] = keep[siblings[:, :1]]
                audio[:, : self.model.context_steps] *= keep
        outputs = model(video, audio, inputs["actions"], inputs["triplets"])
        return (outputs["loss"], outputs) if return_outputs else outputs["loss"]


def full_optimizer(model: SpeakUp, settings: FineTuneConfig) -> torch.optim.AdamW:
    """
    Group predictor weights by learning rate.

    @param: model - Forecast model to update. (SpeakUp)
    @param: settings - Learning rates for each parameter group. (FineTuneConfig)

    Returns:
        torch.optim.AdamW - AdamW optimizer for full fine-tuning.
    """
    model.encoder.requires_grad_(False)
    rates = {
        "control": settings.control_learning_rate or settings.learning_rate,
        "action": settings.action_projection_learning_rate or settings.learning_rate,
        "head": settings.diffusion_head_learning_rate or settings.learning_rate,
        "backbone": settings.learning_rate,
    }
    parameters: dict[str, list[nn.Parameter]] = {name: [] for name in rates}
    for name, parameter in model.predictor.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("control_adapter."):
            group = "control"
        elif name.startswith(("backbone_action_projection.", "diffusion_head.action_projection.")):
            group = "action"
        elif name.startswith("diffusion_head."):
            group = "head"
        else:
            group = "backbone"
        parameters[group].append(parameter)
    return torch.optim.AdamW(
        [{"name": name, "params": parameters[name], "lr": rate} for name, rate in rates.items()],
        fused=next(model.parameters()).is_cuda,
    )


def configure_optimizer(
    model: SpeakUp, settings: FineTuneConfig, arguments: TrainingArguments
) -> torch.optim.Optimizer | None:
    """
    Select trainable layers and set up the optimizer.

    @param: model - Model whose trainable parameters are selected in place. (SpeakUp)
    @param: settings - Adapter and learning-rate settings. (FineTuneConfig)
    @param: arguments - Trainer arguments specifying the device. (TrainingArguments)

    Returns:
        torch.optim.Optimizer | None - Configured optimizer, or None to let the trainer optimize the
        adapter.

    Raises:
        ValueError: If attention adaptation is enabled without adapter mode and a video projection
            rate.
    """
    if settings.attention_rank and (not settings.adapter_only or settings.video_projection_learning_rate is None):
        raise ValueError("Attention adaptation requires adapter_only and a video projection learning rate.")
    if not settings.adapter_only:
        return full_optimizer(model.to(arguments.device), settings)
    model.requires_grad_(False)
    adapter = model.predictor.control_adapter.requires_grad_(True)
    optimizer = None
    projection_rate = settings.video_projection_learning_rate
    if projection_rate is not None:
        projection = model.predictor.diffusion_head.video_output.output_projection.requires_grad_(True)
        attention_parameters = []
        if settings.attention_rank:
            for name, layer in model.predictor.attention_projections().items():
                updated = LowRankProjection(layer, settings.attention_rank)
                model.set_submodule(name, updated)
                attention_parameters.extend((updated.up.weight, updated.down.weight))
        model.to(arguments.device)
        groups = [
            {"params": adapter.parameters(), "lr": settings.learning_rate},
            {"params": projection.parameters(), "lr": projection_rate},
        ]
        if attention_parameters:
            groups.append({"params": attention_parameters, "lr": settings.attention_learning_rate})
        optimizer = torch.optim.AdamW(groups)
    print(f"Trainable parameters {sum(value.numel() for value in model.parameters() if value.requires_grad)}")
    return optimizer


def save_adapter(model: SpeakUp, settings: FineTuneConfig) -> None:
    """
    Save the adapter and any tuned projections.

    @param: model - Fine-tuned model. (SpeakUp)
    @param: settings - Output directory and enabled projection updates. (FineTuneConfig)

    Returns:
        None - The adapter is written to the configured output directory.
    """
    if settings.video_projection_learning_rate is None:
        save_model(model.predictor.control_adapter, settings.output / "control-adapter.safetensors")
        return
    weights = {
        name: parameter.detach().cpu().contiguous()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    save_file(weights, settings.output / "stage2.safetensors")


def train_world_model(
    settings: FineTuneConfig,
    original: PretrainConfig,
    turn_steps: int,
    training: Dataset[dict[str, Tensor]],
    validation: Dataset[dict[str, Tensor]] | None = None,
) -> None:
    """
    Fine-tune the base model and save weights or adapters.

    @param: settings - Fine-tuning and checkpoint settings. (FineTuneConfig)
    @param: original - Original pretraining configuration. (PretrainConfig)
    @param: turn_steps - Number of frames over which the camera moves. (int)
    @param: training - Training clips with controls. (Dataset[dict[str, Tensor]])
    @param: validation - Optional held-out datasets. (Dataset[dict[str, Tensor]] | None)

    Returns:
        None - The run saves its weights in the configured output directory.

    Raises:
        ValueError: If the output overlaps the base run or the projection settings require adapter
            mode.
    """
    if settings.output.resolve().is_relative_to(settings.checkpoint.parent.resolve()):
        raise ValueError("Use an output directory outside the source training run.")
    if settings.video_projection_learning_rate is not None and not settings.adapter_only:
        raise ValueError("Use adapter-only training for a separate video projection learning rate.")
    arguments = TrainingArguments(
        output_dir=str(settings.output),
        per_device_train_batch_size=settings.batch_size,
        per_device_eval_batch_size=settings.batch_size,
        gradient_accumulation_steps=settings.accumulation_steps,
        max_steps=settings.max_steps,
        optim="adamw_torch",
        learning_rate=settings.learning_rate,
        warmup_steps=min(settings.max_steps // 10, 100),
        bf16=True,
        save_strategy="steps" if settings.resume else "no",
        save_steps=settings.checkpoint_steps,
        save_total_limit=2,
        eval_strategy="steps" if validation is not None else "no",
        eval_steps=settings.checkpoint_steps,
        prediction_loss_only=True,
        label_names=["actions"],
        logging_steps=10,
        logging_first_step=True,
        disable_tqdm=True,
        dataloader_num_workers=settings.workers,
        dataloader_drop_last=True,
        remove_unused_columns=False,
        ddp_find_unused_parameters=True,
        report_to=[],
        seed=settings.seed,
    )
    model_config = original.model.model_copy(update={"recorded_controls": settings.recorded_controls})
    objective = original.objective.model_copy(
        update={
            "context_audio": settings.context_audio,
            "video_context_dropout": 0.0,
            "audio_time_shift": settings.audio_time_shift,
        }
    )
    updated = original.model_copy(update={"model": model_config, "objective": objective})
    torch.manual_seed(settings.seed)
    model = ActionConditionedTraining.from_config(updated)
    model.turn_steps = turn_steps
    model.ranking_weight = settings.ranking_weight
    model.ranking_temperature = settings.ranking_temperature
    model.load_control_base(settings.checkpoint)
    optimizer = configure_optimizer(model, settings, arguments)
    model.predictor.activation_checkpointing = True
    primary = arguments.process_index == 0
    if primary:
        if not settings.adapter_only and optimizer is not None:
            for group in optimizer.param_groups:
                size = sum(parameter.numel() for parameter in group["params"])
                print(f"{group['name']} parameters={size:,} lr={group['lr']:g}", flush=True)
        settings.output.mkdir(parents=True, exist_ok=True)
        (settings.output / "config.json").write_text(updated.model_dump_json(indent=2))
        if settings.adapter_only:
            (settings.output / "finetune.json").write_text(settings.model_dump_json(include={"checkpoint"}))
    trainer = StreamingTrainer(
        model=model,
        args=arguments,
        train_dataset=training,
        eval_dataset=validation,
        optimizers=(optimizer, None),
        data_collator=flatten_branches,
    )
    trainer.context_audio_dropout = settings.context_audio_dropout
    resume = get_last_checkpoint(str(settings.output)) if settings.resume and settings.output.is_dir() else None
    with compiler_config.patch(recompile_limit=settings.recompile_limit):
        trainer.train(resume_from_checkpoint=resume)
    if primary:
        if settings.adapter_only:
            save_adapter(model, settings)
        elif settings.resume:
            checkpoint = settings.output / f"checkpoint-{trainer.state.global_step}"
            weights = checkpoint / "model.safetensors"
            with TemporaryDirectory(dir=settings.output) as staging:
                export = Path(staging) / weights.name
                try:
                    export.hardlink_to(weights)
                except OSError:
                    save_model(model, export)
                export.replace(settings.output / weights.name)
        else:
            save_model(model, settings.output / "model.safetensors")


def train_stage2(settings: StageTwoConfig) -> None:
    """
    Build the datasets and convert epochs to steps if needed.

    @param: settings - Data sources, training budget and checkpoint settings. (StageTwoConfig)

    Returns:
        None - The training run writes its results to the configured output directory.
    """
    run = settings.fit
    original = PretrainConfig.from_checkpoint(run.checkpoint)
    original = original.model_copy(update={"encoder": settings.data.encoder_for_forecast(original.encoder)})
    training = ConcatDataset([StageTwoSource(name, settings) for name in (*run.sources, *run.observational_sources)])
    validation = (
        ConcatDataset([StageTwoSource(name, settings) for name in run.validation_sources])
        if run.validation_sources
        else None
    )
    if settings.training_epochs is not None:
        effective_batch = run.batch_size * run.accumulation_steps * int(os.environ.get("WORLD_SIZE", "1"))
        steps_per_epoch = ceil(len(training) / effective_batch)
        run = run.model_copy(
            update={
                "max_steps": settings.training_epochs * steps_per_epoch,
                "checkpoint_steps": min(run.checkpoint_steps, max(1, steps_per_epoch // 2)),
            }
        )
    if int(os.environ.get("RANK", "0")) == 0:
        sizes = [len(dataset) for dataset in training.datasets]
        print(
            f"Training {run.sources + run.observational_sources} sizes={sizes} total={len(training)} steps={run.max_steps}",
            flush=True,
        )
    train_world_model(run, original, settings.data.turn_steps, training, validation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    train_stage2(StageTwoConfig.model_validate(load_run_settings(args.config, args.overrides)))
