import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import save_model
from torch import Tensor
from torch.nn import functional
from torch.utils.data import DataLoader
from SpeakUp.configs.loading import load_run_settings
from SpeakUp.configs.stage_3.stage_3_schema import PolicyRun
from SpeakUp.models.speakup import SpeakUp
from SpeakUp.stage2.data.sources import PanoramaSource
from SpeakUp.stage2.models.spatial import in_view
from SpeakUp.stage3.models.turn import TurnActor, preview_turns
from SpeakUp.stage3.training.grpo import clipped_loss, sample_turns


@torch.no_grad()
def encode_opening(model: SpeakUp, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
    """
    Encode the opening and move target angles to the same device.

    @param: model - Frozen model used to encode the observation. (SpeakUp)
    @param: batch - Opening frames, waveforms and target angles. (dict[str, Tensor])

    Returns:
        tuple[Tensor, Tensor, Tensor] - Video features, audio features and endpoint angles on the model
        device.
    """
    device = model.audio_mask.device
    video, audio = model.encoder.encode_latents(batch["frames"].to(device), batch["waveform"].to(device))
    return *model.normalizer(video, audio), batch["endpoint"].to(device)


@torch.no_grad()
def validate(model: SpeakUp, actor: TurnActor, loader: DataLoader, settings: PolicyRun) -> dict[str, float]:
    """
    Return the fraction of targets visible after each camera strategy by comparing a stationary camera with the full actor, the muted actor and the actor without previews.

    @param: model - Frozen model used to generate turn previews. (SpeakUp)
    @param: actor - Camera policy to score. (TurnActor)
    @param: loader - Batches of held-out openings and target positions. (DataLoader)
    @param: settings - Field of view, action limits and sampling seed. (PolicyRun)

    Returns:
        dict[str, float] - Mean visibility for each camera strategy.
    """
    actor.eval()
    scores: dict[str, list[Tensor]] = {"hold": [], "policy": [], "muted": [], "without_previews": []}
    maximum = settings.data.training_turn_degrees[1]
    field = settings.data.field_of_view_degrees
    for index, batch in enumerate(loader):
        video, audio, endpoint = encode_opening(model, batch)
        scores["hold"].append(in_view(torch.zeros_like(endpoint[:, :1]), endpoint, field))
        for name, sound in (("policy", audio), ("muted", torch.zeros_like(audio)), ("without_previews", audio)):
            generator = torch.Generator(device=video.device).manual_seed(settings.fit.seed + index)
            previews = None if name == "without_previews" else preview_turns(model, video, sound, settings, generator)
            yaw = actor(video, sound, previews).tanh() * maximum
            scores[name].append(in_view(yaw[:, None], endpoint, field))
    return {name: torch.cat(values).mean().item() for name, values in scores.items()}


def train(settings: PolicyRun) -> None:
    """
    Train the turn-selection actor in two stages while keeping the pretrained forecast model frozen.

    First, warm up the actor using annotated source bearings as supervision. Then, refine its turning policy using sampled groups of camera turns and their rewards, encouraging actions that bring the source into view.

    @param: settings - Stage-two checkpoint, training schedule and policy settings. (PolicyRun)

    Returns:
        None - The trained actor is saved for later inference.
    """
    policy = settings.policy
    torch.manual_seed(settings.fit.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = (
        SpeakUp.from_stage2_checkpoint(settings.fit.output, settings.fit.checkpoint).requires_grad_(False).to(device)
    )
    actor = TurnActor(model.encoder_config, policy).to(device)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=policy.learning_rate)
    training, validation = (
        DataLoader(
            PanoramaSource(split, model.encoder_config, settings, opening_only=True),
            batch_size=policy.batch_size,
            shuffle=split == "train",
            num_workers=settings.fit.workers,
        )
        for split in ("train", "validation")
    )
    generator = torch.Generator(device=device).manual_seed(settings.fit.seed)
    batches = iter(training)
    maximum = settings.data.training_turn_degrees[1]
    active_groups = 0
    groups = 0
    for step in range(policy.warmup_steps + policy.grpo_steps):
        batch = next(batches, None)
        if batch is None:
            batches = iter(training)
            batch = next(batches)
        video, audio, endpoint = encode_opening(model, batch)
        previews = None
        if torch.rand(()) >= policy.preview_dropout:
            previews = preview_turns(model, video, audio, settings, generator)
        warmup = step < policy.warmup_steps
        mean = actor(video, audio, previews)
        if warmup:
            target = (endpoint[:, 0] / maximum).clamp(-1, 1)
        else:
            samples, old_log_probs, advantages = sample_turns(mean, endpoint, settings)
            active = advantages.ne(0).any(dim=1).sum().item()
            active_groups += active
            groups += len(video)
            if not active:
                continue
        for update in range(1 if warmup else policy.updates_per_group):
            if update:
                mean = actor(video, audio, previews)
            if warmup:
                loss = functional.mse_loss(mean.tanh(), target)
            else:
                loss = clipped_loss(mean, samples, old_log_probs, advantages, policy.exploration_std, policy.clip_ratio)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        if step % 10 == 0:
            print({"step": step, "loss": loss.item(), "active_groups": active_groups, "groups": groups}, flush=True)
    policy.output.mkdir(parents=True, exist_ok=True)
    save_model(actor, policy.output / "actor.safetensors", metadata={"config": settings.model_dump_json()})
    report = {
        "validation_in_view": validate(model, actor, validation, settings),
        "active_groups": active_groups,
        "groups": groups,
    }
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("overrides", nargs="*")
    arguments = parser.parse_args()
    train(PolicyRun.model_validate(load_run_settings(arguments.config, arguments.overrides)))
