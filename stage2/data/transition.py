from dataclasses import dataclass
from pathlib import Path
import torch
from einops import rearrange
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from configs.schema import EncoderConfig, PretrainConfig
from models.encoders import LatentNormalization
from stage2.configs.policy import PolicyConfig, PolicyInput
from stage2.configs.schema import TransitionConfig
from stage2.data.latents import LatentCacheDataset, stage2_controls
from stage2.models.spatial import angular_distance, pool_grid
from stage2.models.transition import TransitionPredictor


@dataclass(frozen=True)
class TransitionBatch:
    video: Tensor
    audio: Tensor
    controls: Tensor


class TransitionDataset(Dataset[dict[str, Tensor]]):

    def __init__(self, path: Path, known: bool, width: int, branches: int, *, labels: tuple[str, ...] = ()) -> None:
        self.samples = LatentCacheDataset(path)
        self.known, self.width, self.branches = known, width, branches
        self.labels = labels
        if len(self.samples) % branches:
            raise ValueError(f"Incomplete {branches}-branch group in {path}.")

    def __len__(self) -> int:
        return len(self.samples) // self.branches

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        start = index * self.branches
        clips = [self.samples[row] for row in range(start, start + self.branches)]
        video, audio, controls = (torch.stack([clip[name] for clip in clips]) for name in ("video", "audio", "actions"))
        return {
            "video": video,
            "audio": audio,
            "controls": stage2_controls(controls, self.width, self.known),
            **{name: self.samples.read_tensor(start, name)[0] for name in self.labels},
        }


def shuffled_transition_batches(
    datasets: list[TransitionDataset], batch_size: int, workers: int
) -> DataLoader[dict[str, Tensor]]:
    return DataLoader(
        ConcatDataset(datasets), batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True
    )


class RecordedCameraTransitions(Dataset[dict[str, Tensor]]):

    def __init__(self, path: Path, context: int, chunk: int) -> None:
        self.samples = LatentCacheDataset(path)
        self.context, self.chunk = context, chunk

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        endpoint = self.context + self.chunk - 1
        video = self.samples.read_tensor(index, "video", slice(self.context - 1, endpoint + 1, self.chunk))
        actions = self.samples.read_tensor(index, "actions", slice(self.context, endpoint + 1))
        return {"video": video, "turn": actions[:, 0].sum()}


class GameplayPriorDataset(Dataset[dict[str, Tensor]]):

    def __init__(self, path: Path, cutoff: int, history: int) -> None:
        self.samples = LatentCacheDataset(path)
        self.cutoff = cutoff
        self.history = history

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        start = self.cutoff - self.history
        return {
            "video": self.samples.read_tensor(index, "video", slice(self.cutoff - 1, self.cutoff)),
            "audio": self.samples.read_tensor(index, "audio", slice(start, self.cutoff)),
            "actions": self.samples.read_tensor(index, "actions", slice(start, None)),
        }


class TransitionNormalization(LatentNormalization):

    def __init__(self, checkpoint: Path, encoder: EncoderConfig, grid: int) -> None:
        super().__init__(encoder)
        self.grid = grid
        self.video_width, self.audio_width = encoder.video_dimension, 2 * encoder.audio_dimension
        self.load_statistics(checkpoint)
        self.requires_grad_(False)

    def forward(self, video: Tensor, audio: Tensor, controls: Tensor) -> TransitionBatch:
        return TransitionBatch(
            pool_grid(self.video(video.float()), self.grid),
            self.normalize_audio(audio)[..., : self.audio_width],
            controls.float(),
        )

    def normalize_groups(self, first: dict[str, Tensor], *additional: dict[str, Tensor]) -> TransitionBatch:
        device = self.video.mean.device
        inputs = []
        for name in ("video", "audio", "controls"):
            clips = [rearrange(batch[name], "group branch ... -> (group branch) ...") for batch in (first, *additional)]
            combined = torch.cat(clips) if additional else clips[0]
            inputs.append(combined.to(device, non_blocking=True))
        return self(*inputs)


def load_normalized_transition(
    fit: Path,
) -> tuple[TransitionConfig, TransitionPredictor, TransitionNormalization, int]:
    settings = TransitionConfig.from_fit(fit)
    checkpoint = settings.fit.checkpoint
    encoder = PretrainConfig.from_checkpoint(checkpoint).encoder
    device = torch.device("cuda")
    normalizer = TransitionNormalization(checkpoint, encoder, settings.transition.model.grid).to(device)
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


@torch.inference_mode()
def collect_replays(
    caches: list[Path],
    predictor: TransitionPredictor,
    normalizer: TransitionNormalization,
    settings: TransitionConfig,
    policy: PolicyConfig,
    audio_history: int,
) -> dict[str, Replay]:
    width = len(settings.fit.recorded_controls.axis_scales)
    sources = ConcatDataset([TransitionDataset(path, True, width, 3, labels=("bearing", "group")) for path in caches])
    loader = DataLoader(sources, batch_size=policy.cache_batch, num_workers=policy.workers, pin_memory=True)
    groups: dict[str, list[Replay]] = {"stereo": [], "muted": []}
    device = next(predictor.parameters()).device
    context, chunk = predictor.context, predictor.chunk
    turn_scale = max(settings.data.training_turn_degrees)
    half_view = settings.data.field_of_view_degrees / 2
    for values in loader:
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
                predicted_video, predicted_audio = predictor(
                    context_video, hearing[:, :context], context_controls, actions
                )
            observed_audio = hearing[:, context - audio_history : context].mean(dim=1)
            forecast_view = pool_grid(predicted_video[:, -1], 2).flatten(1)
            opening = torch.cat((opening_view, observed_audio[::3]), dim=-1)
            observed = torch.cat((recorded_view, observed_audio), dim=-1)
            forecast = torch.cat((forecast_view, predicted_audio.mean(dim=1)), dim=-1)
            groups[name].append(
                Replay(
                    opening, observed.unflatten(0, (-1, 3)), forecast.unflatten(0, (-1, 3)), visible, commands, rooms
                )
            )
    print(f"Prepared {len(sources)} factual replay episodes.", flush=True)
    return {
        name: Replay(
            torch.cat([row.opening for row in rows]),
            torch.cat([row.observed for row in rows]),
            torch.cat([row.predicted for row in rows]),
            torch.cat([row.visible for row in rows]),
            torch.cat([row.commands for row in rows]),
            torch.cat([row.rooms for row in rows]),
        )
        for name, rows in groups.items()
    }


def sample_policy_batch(stereo: Replay, muted: Replay, batch_size: int) -> PolicyBatch:
    device = stereo.opening.device
    indices = torch.randint(len(stereo.opening), (batch_size,), device=device)
    hear = torch.rand(batch_size, 1, device=device) < 0.5
    opening = torch.where(hear, stereo.opening[indices], muted.opening[indices])
    observed = torch.where(hear[:, None], stereo.observed[indices], muted.observed[indices])
    predicted = torch.where(hear[:, None], stereo.predicted[indices], muted.predicted[indices])
    modes = torch.randint(3, (batch_size, 1, 1), device=device)
    forecasts = torch.where(modes == 2, predicted, actor_input(predicted, "averaged")) * (modes != 0)
    return PolicyBatch(opening, observed, forecasts, stereo.visible[indices], stereo.commands[indices])


def actor_input(predicted: Tensor, mode: PolicyInput) -> Tensor:
    match mode:
        case "observations":
            return torch.zeros_like(predicted)
        case "averaged":
            return predicted.mean(dim=1, keepdim=True).expand_as(predicted)
        case "forecasts":
            return predicted
