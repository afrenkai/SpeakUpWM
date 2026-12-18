import argparse
import os
from math import ceil
from pathlib import Path
import torch
from safetensors.torch import save_file, save_model
from torch import Tensor, nn
from torch.utils.data import ConcatDataset, Dataset
from transformers import Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint
from SpeakUp.configs.loading import load_run_settings
from SpeakUp.configs.schema import PretrainConfig
from SpeakUp.models.speakup import SpeakUp
from SpeakUp.stage2.configs.schema import FineTuneConfig, StageTwoConfig
from SpeakUp.stage2.data.latents import encode_latents
from SpeakUp.stage2.data.sources import StageTwoSource
from SpeakUp.utils.hub import load_control_model


def flatten_branches(rows: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    return {key: torch.cat([row[key] for row in rows]) for key in ("frames", "waveform", "actions")}


class StreamingTrainer(Trainer):
    context_audio_dropout: float

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Tensor],
        return_outputs: bool = False,
        num_items_in_batch: Tensor | int | None = None,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        with torch.no_grad():
            video, audio = encode_latents(inputs["frames"], inputs["waveform"], self.model.encoder)
            video, audio = self.model.normalize(video, audio)
            if model.training and self.context_audio_dropout:
                keep = torch.rand(audio.shape[0], 1, 1, device=audio.device) >= self.context_audio_dropout
                audio[:, : self.model.context_steps] *= keep
        outputs = model(video, audio, inputs["actions"])
        return (outputs["loss"], outputs) if return_outputs else outputs["loss"]


def configure_adapter(
    model: SpeakUp, settings: FineTuneConfig, arguments: TrainingArguments
) -> torch.optim.Optimizer | None:
    if not settings.adapter_only:
        return None
    model.requires_grad_(False)
    adapter = model.predictor.control_adapter.requires_grad_(True)
    optimizer = None
    projection_rate = settings.video_projection_learning_rate
    if projection_rate is not None:
        projection = model.predictor.diffusion_head.video_output.output_projection.requires_grad_(True)
        model.to(arguments.device)
        optimizer = torch.optim.AdamW(
            [
                {"params": adapter.parameters(), "lr": settings.learning_rate},
                {"params": projection.parameters(), "lr": projection_rate},
            ]
        )
    print(f"Trainable parameters {sum(value.numel() for value in model.parameters() if value.requires_grad)}")
    return optimizer


def save_adapter(model: SpeakUp, settings: FineTuneConfig) -> None:
    if not settings.adapter_only:
        return
    if settings.video_projection_learning_rate is None:
        save_model(model.predictor.control_adapter, settings.output / "control-adapter.safetensors")
        return
    weights = {
        name: parameter.detach().cpu().contiguous()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    save_file(weights, settings.output / "stage2.safetensors")


def train_adapter(
    settings: FineTuneConfig,
    original: PretrainConfig,
    training: Dataset[dict[str, Tensor]],
    validation: Dataset[dict[str, Tensor]] | None = None,
) -> None:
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
        save_strategy="no" if settings.adapter_only and not settings.resume else "steps",
        save_steps=settings.checkpoint_steps,
        save_total_limit=2,
        eval_strategy="steps" if validation is not None else "no",
        eval_steps=settings.checkpoint_steps,
        prediction_loss_only=True,
        label_names=["actions"],
        logging_steps=10,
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
    model = load_control_model(settings.checkpoint, updated)
    optimizer = configure_adapter(model, settings, arguments)
    model.predictor.activation_checkpointing = True
    primary = arguments.process_index == 0
    if primary:
        settings.output.mkdir(parents=True, exist_ok=True)
        (settings.output / "config.json").write_text(updated.model_dump_json(indent=2))
        (settings.output / "finetune.json").write_text(settings.model_dump_json(indent=2))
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
    trainer.train(resume_from_checkpoint=resume)
    if primary:
        save_adapter(model, settings)


def train_stage2(settings: StageTwoConfig) -> None:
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
                "checkpoint_steps": max(1, steps_per_epoch // 2),
            }
        )
    train_adapter(run, original, training, validation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    train_stage2(StageTwoConfig.model_validate(load_run_settings(args.config, args.overrides)))
