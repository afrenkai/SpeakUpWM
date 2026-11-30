import argparse
import os
from pathlib import Path
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from transformers import TrainingArguments
from transformers.trainer_utils import get_last_checkpoint
from configs.loading import load_run_settings
from configs.schema import PretrainConfig
from data.clips import build_evaluation_datasets, build_training_dataset
from models.speakup import SpeakUp
from models.world_model import Block
from training.optimization import build_optimizer, build_schedule
from training.trainer import WorldModelTrainer
from training.window_buffer import WindowBuffer


def main(config: PretrainConfig) -> None:
    """Train with frozen encoders and statistics from the configured normalizer.

    Resume from the last checkpoint in the output directory when one exists.
    """
    trainer_config, data = config.trainer, config.data
    windows = (data.segment_frames - config.encoder.total_frames) // data.window_stride + 1
    # Count predictor windows across distributed processes before setting gradient accumulation.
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
