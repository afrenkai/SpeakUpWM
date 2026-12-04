import argparse
import os
from math import ceil
from pathlib import Path
import torch
from safetensors.torch import save_file, save_model
from torch import Tensor, nn
from torch.utils.data import ConcatDataset, Dataset, default_collate
from transformers import Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint
from configs.loading import load_run_settings
from configs.schema import PretrainConfig
from models.speakup import SpeakUp
from stage1.clips import ClipDataset
from stage2.configs.schema import FineTuneConfig, StageTwoConfig
from stage2.data.cache import source_examples
from stage2.data.latents import LatentCacheDataset, encode_latents, stage2_controls
from utils.hub import load_control_model


def collate_clips(rows: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    cached = [clip for clip in rows if "video" in clip]
    streamed = [clip for clip in rows if "frames" in clip]
    if not cached or not streamed:
        return default_collate(rows)
    cached_batch = default_collate(cached)
    streamed_batch = default_collate(streamed)
    actions = torch.cat((cached_batch["actions"], streamed_batch["actions"]))
    return cached_batch | streamed_batch | {"actions": actions}


class LatentTrainer(Trainer):
    context_audio_dropout: float
    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Tensor],
        return_outputs: bool = False,
        num_items_in_batch: Tensor | int | None = None,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        with torch.no_grad():
            if "frames" in inputs:
                video, audio = encode_latents(inputs["frames"], inputs["waveform"], self.model.encoder)
                if "video" in inputs:
                    video = torch.cat((inputs["video"], video))
                    audio = torch.cat((inputs["audio"], audio))
            else:
                video, audio = inputs["video"], inputs["audio"]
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
    training: Dataset[dict[str, Tensor]] | None = None,
    validation: Dataset[dict[str, Tensor]] | None = None,
    *,
    stream_observations: bool = False,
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
        eval_strategy="steps" if validation is not None or settings.validation_caches else "no",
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
    if training is None:
        training = ConcatDataset([LatentCacheDataset(cache) for cache in settings.caches])
    if validation is None and settings.validation_caches:
        validation = ConcatDataset([LatentCacheDataset(cache) for cache in settings.validation_caches])
    primary = arguments.process_index == 0
    if primary:
        settings.output.mkdir(parents=True, exist_ok=True)
        (settings.output / "config.json").write_text(updated.model_dump_json(indent=2))
        (settings.output / "finetune.json").write_text(settings.model_dump_json(indent=2))
    trainer = LatentTrainer(
        model=model,
        args=arguments,
        train_dataset=training,
        eval_dataset=validation,
        optimizers=(optimizer, None),
        data_collator=collate_clips if stream_observations else None,
    )
    trainer.context_audio_dropout = settings.context_audio_dropout
    resume = get_last_checkpoint(str(settings.output)) if settings.resume and settings.output.is_dir() else None
    trainer.train(resume_from_checkpoint=resume)
    if primary:
        save_adapter(model, settings)


class StageTwoControls(Dataset[dict[str, Tensor]]):

    def __init__(self, samples: Dataset[dict[str, Tensor]], known: bool, width: int) -> None:
        self.samples, self.known, self.width = samples, known, width

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        clip = self.samples[index]
        if "frames" in clip:
            actions = clip["waveform"].new_zeros((len(clip["frames"]), self.width + 1))
        else:
            actions = stage2_controls(clip["actions"], self.width, self.known)
        return clip | {"actions": actions}


def train_stage2(settings: StageTwoConfig, stream_observations: bool = False) -> None:
    if settings.training_epochs is None or not settings.fit.recorded_controls.validity_flag:
        raise ValueError("Set the epoch count and enable control validity for mixed Stage 2 training.")
    if stream_observations and not settings.observational_caches:
        raise ValueError("List the observation source names in observational_caches.")
    sources: list[StageTwoControls] = []
    controls = settings.fit.recorded_controls
    width = controls.buttons + len(controls.axis_scales)
    original = PretrainConfig.from_checkpoint(settings.fit.checkpoint)
    encoder = settings.data.encoder_for_forecast(original.encoder)
    budgets = settings.data.source_clips or {}
    for known, paths in ((True, settings.fit.caches), (False, settings.observational_caches)):
        for path in paths:
            source_label = str(path)
            if stream_observations and not known:
                name = path.name
                if name not in budgets:
                    raise ValueError(f"Set data.source_clips.{name} to stream this observation source.")
                examples = [
                    example
                    for example in source_examples(name, original.data, encoder, settings.data.source_catalogs)
                    if not any(token in example.media_path for token in settings.data.held_out_media_tokens)
                ]
                if not examples:
                    raise ValueError(f"No training recordings available for {name}.")
                dataset_settings = original.data.model_copy(
                    update={"clips": budgets[name], "seed": settings.fit.seed, "mirror_probability": 0.0}
                )
                dataset = ClipDataset(examples, dataset_settings, encoder)
                source_label = f"{name} (stream)"
            else:
                dataset = LatentCacheDataset(path)
            source = StageTwoControls(dataset, known, width)
            sources.append(source)
            print(f"{source_label}: {len(source)} training windows.", flush=True)
    training = ConcatDataset(sources)
    validation_sources = [
        StageTwoControls(LatentCacheDataset(path), True, width) for path in settings.fit.validation_caches
    ]
    validation = ConcatDataset(validation_sources) if validation_sources else None
    effective_batch = settings.fit.batch_size * settings.fit.accumulation_steps * int(os.environ.get("WORLD_SIZE", "1"))
    steps_per_epoch = ceil(len(training) / effective_batch)
    run = settings.fit.model_copy(
        update={
            "max_steps": settings.training_epochs * steps_per_epoch,
            "checkpoint_steps": max(1, steps_per_epoch // 2),
        }
    )
    print(f"Training {len(training)} windows for {settings.training_epochs} epochs.", flush=True)
    train_adapter(run, original, training, validation, stream_observations=stream_observations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("overrides", nargs="*")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--section", help="Train from a named section of the configuration.")
    mode.add_argument("--stage2", action="store_true", help="Train on recorded and observational clips.")
    parser.add_argument("--stream-observations", action="store_true", help="Decode observational clips during Stage 2.")
    args = parser.parse_args()
    if args.stream_observations and not args.stage2:
        parser.error("Use --stream-observations with --stage2.")
    settings = load_run_settings(args.config, args.overrides)
    if args.stage2:
        train_stage2(StageTwoConfig.model_validate(settings), args.stream_observations)
    else:
        fit = FineTuneConfig.model_validate(settings if args.section is None else settings[args.section])
        train_adapter(fit, PretrainConfig.from_checkpoint(fit.checkpoint))
