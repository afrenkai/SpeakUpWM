import argparse
from pathlib import Path
import pandas
import torch
import torch.distributed as dist
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from transformers import TrainingArguments
from configs.loading import load_run_settings
from data.clips import WindowDataset, build_dataset, build_evaluation_datasets, build_segment_dataset, key_examples
from data.control_types import ControlLayout
from data.latent_cache import CachedClipDataset, InterleavedClipDataset
from models.encoder_types import FrozenEncoderConfig
from models.joint_encoder import JointEncoder
from models.normalization import AudioVisualNormalizer, RunningMoments
from models.transformers import AdaptiveAttentionBlock
from training.objective import WorldModelObjective, build_objective, checkpoint_weights
from training.optimization import build_optimizer, build_schedule, warmup_ema_update
from training.probe import ProbeCallback
from training.trainer import (
    EmaCallback,
    SlimLsdCallback,
    WorldModelTrainer,
    start_run,
    training_arguments,
)
from training.training_types import PretrainConfig
from training.window_buffer import WindowBuffer


def fit_normalizer(
    dataset: Subset, batch_size: int, workers: int, device: torch.device, world: int
) -> AudioVisualNormalizer:
    video_moments, audio_moments = RunningMoments(), RunningMoments()
    for batch in DataLoader(dataset, batch_size=batch_size, num_workers=workers):
        video_moments.add(batch["video"].to(device).float(), (0, 1, 2))
        audio_moments.add(batch["audio"].to(device).float(), (0, 1))
    if world > 1:
        for moments in (video_moments, audio_moments):
            count = torch.tensor(float(moments.count), dtype=torch.float64, device=device)
            for tensor in (moments.total, moments.squared, count):
                dist.all_reduce(tensor)
            moments.count = int(count.item())
    return AudioVisualNormalizer(*(tensor.cpu() for tensor in [*video_moments.result(), *audio_moments.result()]))


def load_datasets(
    config: PretrainConfig, encoder_config: FrozenEncoderConfig, rank: int
) -> tuple[Dataset, dict[str, Dataset] | None]:
    data_config = config.data
    if data_config.encode_online:
        layout, frames = ControlLayout(), config.encoder.total_frames
        dataset = (
            build_segment_dataset(data_config, encoder_config, frames, layout)
            if data_config.segment_frames is not None
            else build_dataset(data_config, encoder_config, frames, layout)
        )
        if data_config.cue_windows is not None and data_config.cue_period:
            table = pandas.read_parquet(data_config.cue_windows)
            table = table[table.label.isin(data_config.cue_labels)].reset_index(drop=True)
            source = data_config.cue_source
            windows = WindowDataset(
                key_examples(source, data_config.sources[source], table.media_id.tolist()),
                table.start.tolist(),
                data_config.model_copy(update={"mirror_probability": 0.0}),
                encoder_config,
                frames,
                layout,
            )
            dataset = InterleavedClipDataset(dataset, windows, data_config.cue_period)
        if rank == 0:
            print(f"Training on {len(dataset)} raw clips encoded online", flush=True)
        if not data_config.validation_clips:
            return dataset, None
        return dataset, build_evaluation_datasets(data_config, "validation", encoder_config, frames, layout)
    assert data_config.latent_cache is not None
    cache = Path(data_config.latent_cache)
    dataset = (
        ConcatDataset([CachedClipDataset(Path(directory)) for directory in data_config.train_caches])
        if data_config.train_caches
        else CachedClipDataset(cache / "train", data_config.clips)
    )
    if data_config.cue_cache is not None and data_config.cue_period:
        dataset = InterleavedClipDataset(
            dataset, CachedClipDataset(Path(data_config.cue_cache)), data_config.cue_period
        )
    if rank == 0:
        print(f"Training on {len(dataset)} cached clips from {cache}", flush=True)
    if not data_config.validation_clips:
        return dataset, None
    return dataset, {
        directory.name: CachedClipDataset(directory, data_config.validation_clips)
        for directory in sorted((cache / "validation").iterdir())
    }


def build_online_encoder(
    config: PretrainConfig, encoder_config: FrozenEncoderConfig, device: torch.device
) -> JointEncoder | None:
    if not config.data.encode_online:
        return None
    encoder = JointEncoder(encoder_config, device).eval()
    if config.trainer.compile_encoders:
        encoder.video_encoder.features = torch.compile(encoder.video_encoder.features, dynamic=False)
        encoder.audio_encoder = torch.compile(encoder.audio_encoder, dynamic=False).eval()
    return encoder


def load_normalizer(
    output: Path,
    dataset: Dataset,
    config: PretrainConfig,
    arguments: TrainingArguments,
) -> AudioVisualNormalizer:
    normalizer_path = output / "normalizer.pt"
    if not normalizer_path.exists() and config.trainer.normalizer_from:
        normalizer_path = Path(config.trainer.normalizer_from)
    if not normalizer_path.exists() and config.trainer.initialize_from:
        normalizer_path = Path(config.trainer.initialize_from).parent / "normalizer.pt"
    assert normalizer_path.exists() or not config.data.encode_online, "online encoding needs trainer.normalizer_from"
    if normalizer_path.exists():
        state = torch.load(normalizer_path, map_location="cpu", weights_only=True)
        return AudioVisualNormalizer(
            state["video.mean"],
            state["video.standard_deviation"],
            state["audio.mean"],
            state["audio.standard_deviation"],
        )
    rank, world = arguments.process_index, arguments.world_size
    normalizer = fit_normalizer(
        Subset(dataset, range(rank, config.trainer.normalizer_clips, world)),
        config.trainer.batch_size,
        config.data.workers,
        arguments.device,
        world,
    )
    if rank == 0:
        torch.save(normalizer.state_dict(), normalizer_path)
    return normalizer


def warm_up(
    objective: WorldModelObjective,
    config: PretrainConfig,
    encoder_config: FrozenEncoderConfig,
    arguments: TrainingArguments,
) -> None:
    device, batch_size = arguments.device, config.trainer.batch_size
    time_steps = config.encoder.total_frames // encoder_config.video_frames_per_step
    patches = encoder_config.video_patches
    clips = (
        torch.randn(batch_size, time_steps, patches, encoder_config.video_latent_dimension, device=device),
        torch.randn(
            batch_size,
            time_steps + encoder_config.kept_audio_history_steps,
            encoder_config.audio_latent_dimension,
            device=device,
        ),
        torch.zeros(batch_size, time_steps, ControlLayout().dimension, device=device),
        torch.zeros(batch_size, dtype=torch.int64, device=device),
    )
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=arguments.bf16):
        objective(*clips)["loss"].backward()
    for parameter in objective.parameters():
        if parameter.requires_grad and parameter.grad is None:
            parameter.requires_grad_(False)
        parameter.grad = None
    for rows in sorted({batch_size, min(4, batch_size)}) if config.trainer.compile else ():
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=arguments.bf16):
            objective(*(tensor[:rows] for tensor in clips))


def main(config: PretrainConfig) -> None:
    trainer_config, optimizer_config = config.trainer, config.optimizer
    windows_per_item = (
        1
        if config.data.segment_frames is None
        else (config.data.segment_frames - config.encoder.total_frames) // config.data.window_stride + 1
    )
    arguments = training_arguments(trainer_config, config.data, optimizer_config, windows_per_item)
    rank, world = arguments.process_index, arguments.world_size
    output = Path(trainer_config.output)
    resume = start_run(config, trainer_config, arguments)

    encoder_config = config.encoder.resolve(bfloat16=trainer_config.precision == "bf16")
    dataset, validation = load_datasets(config, encoder_config, rank)
    normalizer = load_normalizer(output, dataset, config, arguments)

    torch.manual_seed(config.data.seed)
    objective = build_objective(
        encoder_config, config.encoder.total_frames, config.model, config.objective, normalizer, arguments.device
    )
    if resume is None and trainer_config.initialize_from:
        loaded = objective.load_state_dict(checkpoint_weights(Path(trainer_config.initialize_from), True), strict=False)
        assert not loaded.unexpected_keys, loaded.unexpected_keys
        assert all(name.startswith("inverse_dynamics.") for name in loaded.missing_keys), loaded.missing_keys
        print(f"Initialized from {trainer_config.initialize_from}", flush=True)
    objective.predictor.activation_checkpointing = trainer_config.activation_checkpointing
    objective.predictor.diffusion_head.activation_checkpointing = trainer_config.activation_checkpointing
    torch._dynamo.config.recompile_limit = trainer_config.recompile_limit
    torch._dynamo.config.accumulated_recompile_limit = max(
        trainer_config.recompile_limit, torch._dynamo.config.accumulated_recompile_limit
    )
    if trainer_config.compile:
        for block in objective.predictor.modules():
            if isinstance(block, AdaptiveAttentionBlock):
                block.compile(dynamic=False)
    warm_up(objective, config, encoder_config, arguments)

    batch_size = trainer_config.batch_size
    steps_per_epoch = (len(dataset) // world) // (batch_size * arguments.gradient_accumulation_steps)
    total_steps = max(
        trainer_config.max_steps or steps_per_epoch * trainer_config.epochs, optimizer_config.warmup_steps + 1
    )
    optimizer = build_optimizer(objective, optimizer_config)
    schedule = build_schedule(optimizer, optimizer_config, total_steps)
    averaged = (
        AveragedModel(
            objective,
            multi_avg_fn=warmup_ema_update(trainer_config.ema_decay),
            use_buffers=True,
        )
        if rank == 0
        else None
    )
    if averaged is not None and resume is not None:
        averaged.load_state_dict(torch.load(Path(resume) / "ema.pt", map_location="cpu", weights_only=False))
    callbacks = [
        EmaCallback(averaged, objective),
    ]
    if config.objective.slim_lsd.weight > 0:
        callbacks.append(SlimLsdCallback(objective))
    if trainer_config.probe.caches:
        steps = config.encoder.total_frames // encoder_config.video_frames_per_step
        callbacks.append(ProbeCallback(trainer_config.probe, averaged, steps, output))
    trainer = WorldModelTrainer(
        model=objective,
        args=arguments,
        train_dataset=dataset,
        eval_dataset=validation,
        optimizers=(optimizer, schedule),
        callbacks=callbacks,
        normalizer=objective.normalizer,
        encoder=build_online_encoder(config, encoder_config, arguments.device),
        window_frames=config.encoder.total_frames,
        window_stride=config.data.window_stride,
        buffer=(
            WindowBuffer(config.data.shuffle_windows, config.data.seed + rank)
            if config.data.segment_frames is not None
            else None
        ),
    )
    if rank == 0:
        print(
            f"Global batch {batch_size * windows_per_item * world * arguments.gradient_accumulation_steps} windows; "
            f"{steps_per_epoch} steps per epoch; resume {resume}",
            flush=True,
        )
    trainer.train(resume_from_checkpoint=resume)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    main(PretrainConfig.model_validate(load_run_settings(args.config, args.overrides)))
