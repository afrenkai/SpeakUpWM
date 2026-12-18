from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
import torch
from einops import rearrange
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler
from SpeakUp.configs.schema import EncoderConfig, PretrainConfig
from SpeakUp.models.encoders import JointEncoder, LatentNormalization
from SpeakUp.stage2.configs.policy import PolicyConfig, PolicyInput
from SpeakUp.stage2.configs.schema import TransitionConfig
from SpeakUp.stage2.data.latents import encode_latents
from SpeakUp.stage2.data.sources import StageTwoSource
from SpeakUp.stage2.models.spatial import angular_distance, pool_grid
from SpeakUp.stage2.models.transition import TransitionPredictor


@dataclass(frozen=True)
class TransitionBatch:
    video: Tensor
    audio: Tensor
    controls: Tensor


def shuffled_transition_batches(
    datasets: list[StageTwoSource], batch_size: int, workers: int
) -> DataLoader[dict[str, Tensor]]:
    return DataLoader(
        ConcatDataset(datasets), batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True
    )


class TransitionNormalization(LatentNormalization):

    def __init__(self, checkpoint: Path, encoder: EncoderConfig, grid: int, encode_batch: int) -> None:
        super().__init__(encoder)
        self.grid, self.encode_batch = grid, encode_batch
        self.video_width, self.audio_width = encoder.video_dimension, 2 * encoder.audio_dimension
        self.policy_width = 4 * self.video_width + self.audio_width
        self.load_statistics(checkpoint)
        self.encoder = JointEncoder(encoder).eval()
        self.requires_grad_(False)

    def forward(self, video: Tensor, audio: Tensor, controls: Tensor) -> TransitionBatch:
        return TransitionBatch(
            pool_grid(self.video(video.float()), self.grid),
            self.normalize_audio(audio)[..., : self.audio_width],
            controls.float(),
        )

    @torch.no_grad()
    def normalize_groups(self, *groups: dict[str, Tensor]) -> TransitionBatch:
        device = self.video.mean.device
        batches = []
        for group in groups:
            frames, waveform, actions = (
                rearrange(group[key], "group branch ... -> (group branch) ...")
                for key in ("frames", "waveform", "actions")
            )
            for index in range(0, len(frames), self.encode_batch):
                selection = slice(index, index + self.encode_batch)
                video, audio = encode_latents(
                    frames[selection].to(device, non_blocking=True),
                    waveform[selection].to(device, non_blocking=True),
                    self.encoder,
                )
                batches.append(self(video, audio, actions[selection].to(device, non_blocking=True)))
        return TransitionBatch(
            torch.cat([batch.video for batch in batches]),
            torch.cat([batch.audio for batch in batches]),
            torch.cat([batch.controls for batch in batches]),
        )


def load_normalized_transition(
    fit: Path,
) -> tuple[TransitionConfig, TransitionPredictor, TransitionNormalization, int]:
    settings = TransitionConfig.from_fit(fit)
    checkpoint = settings.fit.checkpoint
    encoder = PretrainConfig.from_checkpoint(checkpoint).encoder
    device = torch.device("cuda")
    normalizer = TransitionNormalization(
        checkpoint, encoder, settings.transition.model.grid, settings.fit.batch_size
    ).to(device)
    predictor = TransitionPredictor.from_checkpoint(fit, settings, encoder, device)
    return settings, predictor, normalizer, encoder.video_rate


@dataclass(frozen=True)
class Replay:
    opening: Tensor
    observed: Tensor
    predicted: Tensor
    visible: Tensor
    commands: Tensor
    rooms: Tensor


@dataclass(frozen=True)
class PolicyBatch:
    opening: Tensor
    observed: Tensor
    forecasts: Tensor
    visible: Tensor
    commands: Tensor


def replay_stream(
    names: tuple[str, ...],
    predictor: TransitionPredictor,
    normalizer: TransitionNormalization,
    settings: TransitionConfig,
    policy: PolicyConfig,
    audio_history: int,
    *,
    training: bool = False,
) -> Iterator[dict[str, Replay]]:
    sources = ConcatDataset([StageTwoSource(name, settings, labels=True) for name in names])
    sampler = (
        RandomSampler(sources, replacement=True, num_samples=policy.batch_size * policy.steps) if training else None
    )
    loader = DataLoader(
        sources, batch_size=policy.stream_batch, sampler=sampler, num_workers=policy.workers, pin_memory=True
    )
    for values in loader:
        yield replay_batch(values, predictor, normalizer, settings, audio_history)


@torch.no_grad()
def replay_batch(
    values: dict[str, Tensor],
    predictor: TransitionPredictor,
    normalizer: TransitionNormalization,
    settings: TransitionConfig,
    audio_history: int,
) -> dict[str, Replay]:
    groups = {}
    device = next(predictor.parameters()).device
    context, chunk = predictor.context, predictor.chunk
    turn_scale = max(settings.data.training_turn_degrees)
    half_view = settings.data.field_of_view_degrees / 2
    batch = normalizer.normalize_groups(values)
    video, audio, controls = batch.video, batch.audio, batch.controls
    context_video = video[:, :context]
    context_controls = controls[:, :context]
    actions = controls[:, context : context + chunk]
    turn = rearrange(actions[..., 1].sum(dim=1), "(batch branch) -> batch branch", branch=3)
    commands = turn / turn_scale
    bearing = values["bearing"].to(device)[:, None]
    visible = angular_distance(turn, bearing) <= half_view
    rooms = values["group"].to(device)
    opening_view = pool_grid(context_video[::3, -1], 2).flatten(1)
    recorded_view = pool_grid(video[:, : context + chunk][:, -1], 2).flatten(1)
    for name, hearing in (("stereo", audio), ("muted", torch.zeros_like(audio))):
        with torch.autocast(device.type, dtype=torch.bfloat16):
            predicted_video, predicted_audio = predictor(context_video, hearing[:, :context], context_controls, actions)
        observed_audio = hearing[:, context - audio_history : context].mean(dim=1)
        forecast_view = pool_grid(predicted_video[:, -1], 2).flatten(1)
        opening = torch.cat((opening_view, observed_audio[::3]), dim=-1)
        observed = torch.cat((recorded_view, observed_audio), dim=-1)
        forecast = torch.cat((forecast_view, predicted_audio.mean(dim=1)), dim=-1)
        groups[name] = Replay(
            opening, observed.unflatten(0, (-1, 3)), forecast.unflatten(0, (-1, 3)), visible, commands, rooms
        )
    return groups


def sample_policy_batch(stereo: Replay, muted: Replay) -> PolicyBatch:
    device = stereo.opening.device
    batch_size = len(stereo.opening)
    hear = torch.rand(batch_size, 1, device=device) < 0.5
    opening = torch.where(hear, stereo.opening, muted.opening)
    observed = torch.where(hear[:, None], stereo.observed, muted.observed)
    predicted = torch.where(hear[:, None], stereo.predicted, muted.predicted)
    modes = torch.randint(3, (batch_size, 1, 1), device=device)
    forecasts = torch.where(modes == 2, predicted, actor_input(predicted, "averaged")) * (modes != 0)
    return PolicyBatch(opening, observed, forecasts, stereo.visible, stereo.commands)


def actor_input(predicted: Tensor, mode: PolicyInput) -> Tensor:
    match mode:
        case "observations":
            return torch.zeros_like(predicted)
        case "averaged":
            return predicted.mean(dim=1, keepdim=True).expand_as(predicted)
        case "forecasts":
            return predicted
