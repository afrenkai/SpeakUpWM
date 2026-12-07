import argparse
import json
from functools import partial
from pathlib import Path
import torch
from pydantic import TypeAdapter
from safetensors.torch import load_file, save_file, save_model
from torch import Tensor
from torch.distributions import Bernoulli, Categorical
from torch.nn import functional
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import ConcatDataset, DataLoader, Dataset, TensorDataset
from configs.loading import load_run_settings
from configs.schema import PretrainConfig
from stage2.configs.policy import (
    GameplayPriorConfig,
    InspectionPolicyConfig,
    NavigationBackbone,
    NavigationPolicyConfig,
    NavigationTrainingReport,
    NavigationValidation,
    PanoramaPolicyConfig,
    ReplayPolicyConfig,
)
from stage2.configs.schema import TransitionConfig
from stage2.data.latents import stage2_controls
from stage2.data.transition import (
    GameplayPriorDataset,
    PolicyBatch,
    Replay,
    TransitionBatch,
    TransitionNormalization,
    collect_replays,
    load_normalized_transition,
    sample_policy_batch,
)
from stage2.evals.policy import evaluate_greedy_policy, evaluate_policy
from stage2.models.policy import GameplayPrior, NavigationPolicy
from stage2.models.transition import InspectionActor


def actor_critic_loss(
    actor: InspectionActor, batch: PolicyBatch, cost: float, settings: PanoramaPolicyConfig
) -> Tensor:
    logits, first_value = actor.inspect(batch.opening, batch.forecasts, batch.commands)
    turn = Categorical(logits=logits)
    action = turn.sample()
    rows = torch.arange(len(action), device=action.device)
    confirmation, final_value = actor.confirm(batch.opening, batch.observed[rows, action], action)
    confirm = Bernoulli(logits=confirmation)
    answer = confirm.sample()
    final_reward = answer * (2 * batch.visible[rows, action].float() - 1)
    reward = final_reward - cost * (action != 1)
    policy_loss = -(
        turn.log_prob(action) * (reward - first_value).detach()
        + confirm.log_prob(answer) * (final_reward - final_value).detach()
    ).mean()
    value = functional.mse_loss(first_value, reward) + functional.mse_loss(final_value, final_reward)
    entropy = turn.entropy().mean() + confirm.entropy().mean()
    return policy_loss + settings.value_weight * value - settings.entropy_weight * entropy


def replay_loss(actor: InspectionActor, batch: PolicyBatch, cost: float, settings: ReplayPolicyConfig) -> Tensor:
    logits = actor.inspect(batch.opening, batch.forecasts, batch.commands)[0] / settings.temperature
    confirmation = actor.confirm_all(batch.opening, batch.observed)
    outcomes = batch.visible.float()
    actions = Categorical(logits=logits)
    utility = confirmation.detach().sigmoid() * (2 * outcomes - 1) - cost * (batch.commands != 0)
    steering = -(actions.probs * utility).sum(dim=-1).mean() - settings.entropy_weight * actions.entropy().mean()
    verdict = functional.binary_cross_entropy_with_logits(confirmation, outcomes)
    return steering + verdict


def train_policy(data: dict[str, Replay], cost: float, policy: InspectionPolicyConfig, seed: int) -> InspectionActor:
    torch.manual_seed(seed)
    stereo, muted = data["stereo"], data["muted"]
    actor = InspectionActor(stereo.opening.shape[-1], policy.hidden).to(stereo.opening.device)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=policy.learning_rate)
    if isinstance(policy, ReplayPolicyConfig):
        objective = partial(replay_loss, settings=policy)
        progress = {1, policy.steps, *range(100, policy.steps, 100)}
    else:
        objective = partial(actor_critic_loss, settings=policy)
        progress = set()
    for step in range(1, policy.steps + 1):
        batch = sample_policy_batch(stereo, muted, policy.batch_size)
        loss = objective(actor, batch, cost)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in progress:
            print(f"Policy step {step}/{policy.steps}, objective {loss.item():.4f}.", flush=True)
    return actor.eval()


def fit_inspection(fit: Path, cache: Path, configuration: Path, output: Path | None = None) -> None:
    policy = TypeAdapter(InspectionPolicyConfig).validate_python(load_run_settings(configuration, []))
    settings, predictor, normalizer, audio_history = load_normalized_transition(fit)
    seed, cost, draws = settings.fit.seed, settings.evaluation.move_cost, settings.evaluation.bootstrap_draws
    if isinstance(policy, ReplayPolicyConfig):
        output_name, allow_existing = "replay-policy", False
        evaluate = partial(evaluate_policy, policy=policy, cost=cost, seed=seed, draws=draws)
        reports = {"validation": "validation-results.json", "test": "test-results.json"}
    else:
        output_name, allow_existing = "one-policy", True
        evaluate = partial(evaluate_greedy_policy, cost=cost)
        reports = {"test": "policy-results.json"}
    destination = output if output is not None else fit / output_name
    destination.mkdir(parents=True, exist_ok=allow_existing)
    training = collect_replays(
        sorted(cache.glob("panorama-train-*")), predictor, normalizer, settings, policy, audio_history
    )
    actor = train_policy(training, cost, policy, seed)
    save_model(actor, destination / "inspection-policy.safetensors")
    (destination / "policy-config.json").write_text(policy.model_dump_json(indent=2) + "\n")
    for split, filename in reports.items():
        heldout = collect_replays([cache / f"panorama-{split}"], predictor, normalizer, settings, policy, audio_history)
        report = json.dumps(evaluate(actor, heldout), indent=2) + "\n"
        (destination / filename).write_text(report)
        if isinstance(policy, PanoramaPolicyConfig):
            print(report, flush=True)


class Trajectories(Dataset[tuple[Tensor, Tensor, Tensor, Tensor]]):
    def __init__(self, root: Path, backbone: NavigationBackbone, stereo: bool) -> None:
        self.scenes = [load_file(path) for path in sorted(root.glob("*.safetensors"))]
        self.backbone, self.stereo = backbone, stereo
        self.clips: list[tuple[int, int, int, int]] = []
        for scene, data in enumerate(self.scenes):
            start = 0
            for goal, length in enumerate(data["lengths"].tolist()):
                self.clips.append((scene, goal, start, start + length))
                start += length
            if start != len(data["targets"]):
                raise ValueError("The trajectory lengths do not cover the recorded actions.")
        if not self.clips:
            raise ValueError(f"No navigation trajectories in {root}.")

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        scene, goal, start, stop = self.clips[index]
        data = self.scenes[scene]
        sound = data["sound"][start:stop].float()
        return (
            data[f"{self.backbone}_vision"][start:stop].float(),
            sound if self.stereo else torch.zeros_like(sound),
            data[f"{self.backbone}_goal"][goal].float(),
            data["targets"][start:stop],
        )


def collate(batch: list[tuple[Tensor, Tensor, Tensor, Tensor]]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    vision = pad_sequence([sample[0] for sample in batch], batch_first=True)
    sound = pad_sequence([sample[1] for sample in batch], batch_first=True)
    goals = torch.stack([sample[2] for sample in batch])
    targets = pad_sequence([sample[3] for sample in batch], batch_first=True, padding_value=-100)
    return vision, sound, goals, targets


def previous_actions(target: Tensor, actions: int) -> Tensor:
    prefix = torch.full_like(target[:, :1], actions)
    return torch.cat((prefix, torch.where(target[:, :-1] >= 0, target[:, :-1], actions)), dim=1)


@torch.inference_mode()
def validate(
    actor: NavigationPolicy, batches: DataLoader[tuple[Tensor, Tensor, Tensor, Tensor]], device: torch.device
) -> NavigationValidation:
    actor.eval()
    totals = torch.zeros((3,), device=device)
    for batch in batches:
        vision, sound, goal, target = (item.to(device, non_blocking=True) for item in batch)
        outputs = actor(vision, sound, goal, previous_actions(target, actor.actions))[0]
        loss = functional.cross_entropy(outputs.flatten(0, 1), target.flatten(), reduction="sum")
        totals += torch.stack((loss, (outputs.argmax(dim=-1) == target).sum(), (target >= 0).sum()))
    return NavigationValidation(nll=float(totals[0] / totals[2]), action_accuracy=float(totals[1] / totals[2]))


def fit_navigation(
    assets: Path, output: Path, backbone: NavigationBackbone, stereo: bool, config: NavigationPolicyConfig
) -> None:
    if (output / "training.json").is_file():
        return
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    training = Trajectories(assets / "train", backbone, stereo)
    heldout = Trajectories(assets / "validation", backbone, stereo)
    vision, sound, goal, target = training[0]
    dimensions = (vision.shape[-1], sound.shape[-1])
    actor = NavigationPolicy.from_config(config, *dimensions).to(device)
    generator = torch.Generator().manual_seed(config.seed)
    batches = DataLoader(
        training,
        batch_size=config.episode_batch,
        shuffle=True,
        collate_fn=collate,
        generator=generator,
        pin_memory=True,
    )
    validation = DataLoader(heldout, batch_size=config.episode_batch, collate_fn=collate, pin_memory=True)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=config.learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.epochs)
    best = float("inf")
    best_epoch = 0
    history = []
    print(
        f"{backbone} stereo={stereo}: {len(training)} training trajectories, {len(heldout)} validation trajectories",
        flush=True,
    )
    for epoch in range(1, config.epochs + 1):
        actor.train()
        for batch in batches:
            vision, sound, goal, target = (item.to(device, non_blocking=True) for item in batch)
            outputs = actor(vision, sound, goal, previous_actions(target, actor.actions))[0]
            loss = functional.cross_entropy(outputs.flatten(0, 1), target.flatten())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        scores = validate(actor, validation, device)
        history.append(scores)
        if scores.nll < best:
            temporary = output / "policy.partial"
            save_file(
                {name: value.detach().to("cpu", copy=True) for name, value in actor.state_dict().items()}, temporary
            )
            temporary.replace(output / "policy.safetensors")
            best, best_epoch = scores.nll, epoch
        print(
            f"epoch {epoch}/{config.epochs} validation NLL {scores.nll:.4f}, accuracy {scores.action_accuracy:.3f}",
            flush=True,
        )
    result = NavigationTrainingReport(
        backbone=backbone,
        stereo=stereo,
        input_dimensions=dimensions,
        configuration=config,
        train_trajectories=len(training),
        validation_trajectories=len(heldout),
        train_actions=sum(len(scene["targets"]) for scene in training.scenes),
        validation_actions=sum(len(scene["targets"]) for scene in heldout.scenes),
        policy_parameters=sum(weight.numel() for weight in actor.parameters()),
        best_epoch=best_epoch,
        validation=history,
    )
    temporary = output / "training.partial"
    temporary.write_text(result.model_dump_json(indent=2) + "\n")
    temporary.replace(output / "training.json")


@torch.no_grad()
def read_contexts(
    fit: TransitionConfig, source: PretrainConfig, policy: GameplayPriorConfig, device: torch.device
) -> TransitionBatch:
    data = ConcatDataset(
        [
            GameplayPriorDataset(path, source.encoder.context_frames, source.encoder.video_rate)
            for path in fit.fit.caches
            if path.name.startswith("opencs2-")
        ]
    )
    loader = DataLoader(data, batch_size=policy.batch, num_workers=fit.transition.workers, pin_memory=True)
    normalizer = TransitionNormalization(fit.fit.checkpoint, source.encoder, 2).to(device)
    video, audio, controls = [], [], []
    for row in loader:
        actions = stage2_controls(row["actions"].to(device), len(fit.fit.recorded_controls.axis_scales), True)
        batch = normalizer(row["video"].to(device), row["audio"].to(device), actions)
        video.append(batch.video.cpu())
        audio.append(batch.audio.cpu())
        controls.append(batch.controls.cpu())
    return TransitionBatch(torch.cat(video), torch.cat(audio), torch.cat(controls))


def fit_gameplay_prior(fit: Path, config: Path) -> None:
    settings = TransitionConfig.from_fit(fit)
    policy = GameplayPriorConfig.model_validate(load_run_settings(config, []))
    source = PretrainConfig.from_checkpoint(settings.fit.checkpoint)
    device = torch.device("cuda")
    torch.manual_seed(settings.fit.seed)
    prior = GameplayPrior(
        policy,
        source.encoder.video_dimension,
        2 * source.encoder.audio_dimension,
        settings.fit.recorded_controls.axis_scales[:2],
    ).to(device)
    data = read_contexts(settings, source, policy, device)
    print(f"Fitting the action prior on {len(data.video)} gameplay windows.", flush=True)
    cutoff = source.encoder.video_rate
    camera = (data.controls[:, cutoff:, 1:3].to(device) / prior.camera_scales).asinh()
    prior.camera_limit.copy_(camera.flatten(0, 1).abs().quantile(policy.camera_quantile, dim=0))
    loader = DataLoader(TensorDataset(data.video, data.audio, data.controls), batch_size=policy.batch, shuffle=True)
    optimizer = torch.optim.AdamW(prior.parameters(), lr=policy.learning_rate)
    for epoch in range(1, policy.epochs + 1):
        objective = 0.0
        for video, audio, controls in loader:
            video, audio, controls = video.to(device), audio.to(device), controls.to(device)
            heard = torch.rand((len(audio), 1, 1), device=device) >= policy.audio_dropout
            log_likelihood = prior.log_likelihood(video, audio * heard, controls[:, :cutoff], controls[:, cutoff:])
            loss = -log_likelihood.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prior.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            objective += loss.item() * len(video)
        if epoch == 1 or epoch % 6 == 0 or epoch == policy.epochs:
            print(f"Action prior epoch {epoch}/{policy.epochs}, NLL {objective / len(data.video):.4f}.", flush=True)
    # CUDA packs GRU parameters into one storage. Save each parameter in its own storage.
    weights = {name: value.detach().to(device="cpu", copy=True) for name, value in prior.state_dict().items()}
    temporary = fit / "action-prior.partial"
    save_file(weights, temporary)
    temporary.replace(fit / "action-prior.safetensors")
    (fit / "action-prior.json").write_text(policy.model_dump_json(indent=2) + "\n")


def command_line() -> None:
    parser = argparse.ArgumentParser(description="Train policies on frozen audiovisual features or latent replays.")
    commands = parser.add_subparsers(dest="command", required=True)
    inspection = commands.add_parser("inspection", help="Fit the inspection actor on panorama replays.")
    inspection.add_argument("fit", type=Path)
    inspection.add_argument("cache", type=Path)
    inspection.add_argument("configuration", type=Path)
    inspection.add_argument("output", type=Path, nargs="?")

    navigation = commands.add_parser("navigation", help="Fit the recurrent navigation policy.")
    navigation.add_argument("assets", type=Path)
    navigation.add_argument("output", type=Path)
    navigation.add_argument("config", type=Path)
    navigation.add_argument("--backbone", choices=("speakup", "vjepa21_b"), required=True)
    navigation.add_argument("--stereo", action="store_true")

    gameplay = commands.add_parser("gameplay-prior", help="Fit the action prior on recorded gameplay.")
    gameplay.add_argument("fit", type=Path)
    gameplay.add_argument("config", type=Path)

    args = parser.parse_args()
    if args.command == "inspection":
        fit_inspection(args.fit, args.cache, args.configuration, args.output)
    elif args.command == "navigation":
        settings = NavigationPolicyConfig.model_validate(load_run_settings(args.config, []))
        fit_navigation(args.assets, args.output, args.backbone, args.stereo, settings)
    else:
        fit_gameplay_prior(args.fit, args.config)


if __name__ == "__main__":
    command_line()
