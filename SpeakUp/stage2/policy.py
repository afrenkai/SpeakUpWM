import argparse
import json
from collections.abc import Iterator
from functools import partial
from pathlib import Path
import torch
from pydantic import TypeAdapter
from safetensors.torch import save_model
from torch import Tensor
from torch.distributions import Bernoulli, Categorical
from torch.nn import functional
from SpeakUp.configs.loading import load_run_settings
from SpeakUp.stage2.configs.policy import InspectionPolicyConfig, PanoramaPolicyConfig, ReplayPolicyConfig
from SpeakUp.stage2.data.transition import (
    PolicyBatch,
    Replay,
    load_normalized_transition,
    replay_stream,
    sample_policy_batch,
)
from SpeakUp.stage2.evaluation.policy import evaluate_greedy_policy, evaluate_policy
from SpeakUp.stage2.models.transition import InspectionActor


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


def train_policy(
    data: Iterator[dict[str, Replay]],
    cost: float,
    policy: InspectionPolicyConfig,
    seed: int,
    width: int,
    device: torch.device,
) -> InspectionActor:
    torch.manual_seed(seed)
    if policy.batch_size % policy.stream_batch:
        raise ValueError("Policy batch size must be divisible by stream_batch.")
    accumulation = policy.batch_size // policy.stream_batch
    actor = InspectionActor(width, policy.hidden).to(device)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=policy.learning_rate)
    if isinstance(policy, ReplayPolicyConfig):
        objective = partial(replay_loss, settings=policy)
        progress = {1, policy.steps, *range(100, policy.steps, 100)}
    else:
        objective = partial(actor_critic_loss, settings=policy)
        progress = set()
    for step in range(1, policy.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.zeros((), device=device)
        for microstep in range(accumulation):
            examples = next(data)
            batch = sample_policy_batch(examples["stereo"], examples["muted"])
            objective_loss = objective(actor, batch, cost) / accumulation
            objective_loss.backward()
            loss += objective_loss.detach()
        optimizer.step()
        if step in progress:
            print(f"Policy step {step}/{policy.steps}, objective {loss.item():.4f}.", flush=True)
    return actor.eval()


def fit_inspection(fit: Path, configuration: Path, output: Path | None = None) -> None:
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
    training = replay_stream(("panorama-train",), predictor, normalizer, settings, policy, audio_history, training=True)
    actor = train_policy(training, cost, policy, seed, normalizer.policy_width, normalizer.video.mean.device)
    save_model(actor, destination / "inspection-policy.safetensors")
    (destination / "policy-config.json").write_text(policy.model_dump_json(indent=2) + "\n")
    for split, filename in reports.items():
        heldout = replay_stream((f"panorama-{split}",), predictor, normalizer, settings, policy, audio_history)
        report = json.dumps(evaluate(actor, heldout), indent=2) + "\n"
        (destination / filename).write_text(report)
        if isinstance(policy, PanoramaPolicyConfig):
            print(report, flush=True)


def command_line() -> None:
    parser = argparse.ArgumentParser(description="Train policies on frozen audiovisual features or latent replays.")
    commands = parser.add_subparsers(dest="command", required=True)
    inspection = commands.add_parser("inspection", help="Fit the inspection actor on panorama replays.")
    inspection.add_argument("fit", type=Path)
    inspection.add_argument("configuration", type=Path)
    inspection.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    fit_inspection(args.fit, args.configuration, args.output)


if __name__ == "__main__":
    command_line()
