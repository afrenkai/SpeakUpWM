from math import log, pi
from typing import NamedTuple, Self
import torch
from beartype import beartype
from einops import rearrange, repeat
from jaxtyping import Float, Integer, jaxtyped
from torch import Tensor, nn
from torch.nn import functional
from stage2.configs.policy import ActionSelection, GameButton, GameplayPriorConfig, NavigationPolicyConfig
from stage2.data.latents import pack_game_actions, stage2_controls
from stage2.data.omniecho_nav_types import PolicyAction
from stage2.data.transition import TransitionBatch
from stage2.models.spatial import pool_grid
from stage2.models.transition import TransitionPredictor


@jaxtyped(typechecker=beartype)
def action_probabilities(
    logits: Float[Tensor, "batch action"], selection: ActionSelection, epsilon: float, temperature: float
) -> Float[Tensor, "batch action"]:
    if selection == "softmax":
        return (logits / temperature).softmax(dim=-1)
    greedy = functional.one_hot(logits.argmax(dim=-1), num_classes=logits.shape[-1]).to(logits)
    if selection == "epsilon_greedy":
        return greedy * (1 - epsilon) + epsilon / logits.shape[-1]
    return greedy


class NavigationPolicy(nn.Module):

    def __init__(
        self,
        pixel_width: int,
        sound_width: int,
        visual_features: int,
        audio_features: int,
        width: int,
        layers: int,
        actions: int,
    ) -> None:
        super().__init__()
        self.actions = actions
        self.visual = nn.Sequential(nn.LayerNorm(pixel_width), nn.Linear(pixel_width, visual_features))
        self.audio = nn.Sequential(nn.LayerNorm(sound_width), nn.Linear(sound_width, audio_features, bias=False))
        self.input = nn.Sequential(
            nn.Linear(visual_features * 2 + audio_features + actions + 1, width), nn.LayerNorm(width), nn.SiLU()
        )
        self.history = nn.GRU(width, width, layers, batch_first=True)
        self.output = nn.Linear(width, actions)

    @classmethod
    def from_config(cls, config: NavigationPolicyConfig, visual_width: int, audio_width: int) -> Self:
        return cls(
            visual_width,
            audio_width,
            config.visual_features,
            config.audio_features,
            config.width,
            config.layers,
            len(PolicyAction),
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        vision: Float[Tensor, "batch time visual"],
        sound: Float[Tensor, "batch time acoustic"],
        goal: Float[Tensor, "batch visual"],
        previous: Integer[Tensor, "batch time"],
        hidden: Float[Tensor, "layers batch width"] | None = None,
    ) -> tuple[Float[Tensor, "batch time actions"], Float[Tensor, "layers batch width"]]:
        goal = self.visual(goal)[:, None].expand(-1, vision.shape[1], -1)
        controls = functional.one_hot(previous, self.actions + 1).to(vision)
        sequence, updated = self.history(
            self.input(torch.cat((self.visual(vision), self.audio(sound), goal, controls), dim=-1)), hidden
        )
        return self.output(sequence), updated


class ActionMixture(NamedTuple):
    logits: Tensor
    camera_mean: Tensor
    camera_scale: Tensor
    button_logits: Tensor


class GameplayPrior(nn.Module):

    def __init__(
        self, configuration: GameplayPriorConfig, video_width: int, audio_width: int, camera_scales: tuple[float, ...]
    ) -> None:
        super().__init__()
        self.components = configuration.components
        self.minimum_scale = configuration.minimum_scale
        self.buttons = len(GameButton)
        width = configuration.width
        self.video = nn.Sequential(nn.LayerNorm(4 * video_width), nn.Linear(4 * video_width, width))
        self.audio = nn.Sequential(nn.LayerNorm(audio_width), nn.Linear(audio_width, width, bias=False))
        self.history = nn.GRU(2 + self.buttons, width, batch_first=True)
        self.output = nn.Linear(width, configuration.components * (5 + self.buttons))
        self.register_buffer("camera_scales", torch.tensor(camera_scales), persistent=False)
        self.register_buffer("camera_limit", torch.full((2,), torch.inf))

    def latent_actions(self, controls: Tensor) -> Tensor:
        actions = torch.cat(((controls[..., 1:3] / self.camera_scales).asinh(), controls[..., 5:]), dim=-1)
        return actions * controls[..., :1]

    def condition(self, video: Tensor, audio: Tensor, controls: Tensor) -> tuple[Tensor, Tensor]:
        opening = pool_grid(video[:, -1:], 2).flatten(1)
        state = functional.silu(self.video(opening) + self.audio(audio.mean(dim=1)))[None]
        actions = self.latent_actions(controls)
        if actions.shape[1] > 1:
            state = self.history(actions[:, :-1], state)[1]
        return state, actions[:, -1:]

    def decode(self, hidden: Tensor) -> ActionMixture:
        values = rearrange(
            self.output(hidden), "b t (mixture parameter) -> b t mixture parameter", mixture=self.components
        )
        weights, mean, raw_scale, buttons = values.split((1, 2, 2, self.buttons), dim=-1)
        return ActionMixture(weights.squeeze(-1), mean, functional.softplus(raw_scale) + self.minimum_scale, buttons)

    def log_likelihood(self, video: Tensor, audio: Tensor, controls: Tensor, target: Tensor) -> Tensor:
        state, start = self.condition(video, audio, controls)
        actual = self.latent_actions(target)
        hidden = self.history(torch.cat((start, actual[:, :-1]), dim=1), state)[0]
        mixture = self.decode(hidden)
        camera, buttons = actual[:, :, None, :].split((2, self.buttons), dim=-1)
        deviation = (camera - mixture.camera_mean) / mixture.camera_scale
        camera_score = (-0.5 * (deviation.square() + log(2 * pi)) - mixture.camera_scale.log()).sum(dim=-1)
        button_score = -(functional.softplus(mixture.button_logits) - buttons * mixture.button_logits).sum(dim=-1)
        return (mixture.logits.log_softmax(dim=-1) + camera_score + button_score).logsumexp(dim=-1)

    @jaxtyped(typechecker=beartype)
    def propose(
        self,
        video: Float[Tensor, "batch video_history patch visual"],
        audio: Float[Tensor, "batch audio_history acoustic"],
        controls: Float[Tensor, "batch control_history axis"],
        horizon: int,
        count: int,
        generator: torch.Generator,
    ) -> Float[Tensor, "batch candidate time axis"]:
        if horizon < 1 or count < 1:
            raise ValueError("Request at least one action and one candidate.")
        state, last = self.condition(video, audio, controls)
        state = repeat(state, "layer b f -> layer (b c) f", c=count)
        last = repeat(last, "b time f -> (b c) time f", c=count)
        rows = torch.arange(last.shape[0], device=last.device)
        future = []
        for step in range(horizon):
            hidden, state = self.history(last, state)
            mixture = self.decode(hidden)
            probabilities = mixture.logits[:, 0].softmax(dim=-1)
            choice = torch.multinomial(probabilities, num_samples=1, generator=generator).squeeze(-1)
            mean = mixture.camera_mean[rows, 0, choice]
            scale = mixture.camera_scale[rows, 0, choice]
            noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
            latent = (mean + scale * noise).clamp(-self.camera_limit, self.camera_limit)
            probability = mixture.button_logits[rows, 0, choice].sigmoid()
            buttons = (
                torch.rand(probability.shape, device=probability.device, generator=generator) < probability
            ).float()
            last = torch.cat((latent, buttons), dim=-1)[:, None]
            future.append(pack_game_actions(latent.sinh() * self.camera_scales, buttons, full_buttons=True))
        packed = stage2_controls(torch.stack(future, dim=1), controls.shape[-1] - 1, True)
        return rearrange(packed, "(b candidate) t a -> b candidate t a", candidate=count)


class GameplayPlanner:
    def __init__(self, prior: GameplayPrior, predictor: TransitionPredictor, history_steps: int) -> None:
        self.prior, self.predictor, self.history_steps = prior, predictor, history_steps

    def propose(self, history: TransitionBatch, horizon: int, count: int, generator: torch.Generator) -> Tensor:
        return self.prior.propose(
            history.video,
            history.audio[:, -self.history_steps :],
            history.controls[:, -self.history_steps :],
            horizon,
            count,
            generator,
        )

    @jaxtyped(typechecker=beartype)
    def goal_errors(
        self,
        history: TransitionBatch,
        goal: Float[Tensor, "batch patch feature"],
        candidates: Float[Tensor, "batch candidate time axis"],
        *,
        geometry_only: bool = False,
    ) -> Float[Tensor, "batch candidate"]:
        count = candidates.shape[1]
        actions = rearrange(candidates, "b c t a -> (b c) t a")
        camera = self.predictor.camera
        if geometry_only:
            if camera is None:
                raise ValueError("The geometry baseline requires camera projection.")
            endpoints = camera(repeat(history.video[:, -1], "b p f -> (b c) p f", c=count), actions).patches[:, -1]
        else:
            context = self.predictor.context
            if min(history.video.shape[1], history.audio.shape[1], history.controls.shape[1]) < context:
                raise ValueError(f"Supply at least {context} observed steps for the forecaster.")
            video, audio, controls = (
                repeat(tensor[:, -context:], "b ... -> (b c) ...", c=count)
                for tensor in (history.video, history.audio, history.controls)
            )
            with torch.autocast(video.device.type, dtype=torch.bfloat16, enabled=video.is_cuda):
                endpoints = self.predictor.rollout(video, audio, controls, actions)[0][:, -1]
        endpoints = rearrange(endpoints, "(b c) patch feature -> b c patch feature", c=count)
        return (endpoints - goal[:, None]).abs().mean(dim=(-1, -2))
