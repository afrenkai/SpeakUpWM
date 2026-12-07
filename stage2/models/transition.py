from math import radians, tan
from pathlib import Path
from typing import Self
import torch
from beartype import beartype
from einops import rearrange
from jaxtyping import Float, Integer, jaxtyped
from safetensors.torch import load_model
from torch import Tensor, nn
from torch.nn import functional
from configs.schema import EncoderConfig
from stage2.configs.policy import PanoramaPolicyConfig
from stage2.configs.schema import TransitionConfig, TransitionModelConfig
from stage2.models.spatial import CameraRotation, ProjectedView, pool_grid


@jaxtyped(typechecker=beartype)
def spectrum_features(waveform: Float[Tensor, "batch 2 samples"], bins: int) -> Float[Tensor, "batch bins feature"]:
    segments = rearrange(waveform.float(), "batch ear (time samples) -> batch time ear samples", time=bins)
    left, right = segments.unbind(dim=2)
    window = torch.hann_window(left.shape[-1], device=left.device)
    spectrum = torch.fft.rfft((left + right) * (window / 2)).abs().square()
    bands = functional.adaptive_avg_pool1d(spectrum.log1p(), 48)
    cross = torch.fft.rfft(left).conj() * torch.fft.rfft(right)
    correlation = torch.fft.irfft(cross / cross.abs().clamp_min(1e-8))
    lag = min(48, correlation.shape[-1] // 2)
    delays = torch.cat((correlation[..., -lag:], correlation[..., : lag + 1]), dim=-1)
    level = right.square().mean(dim=-1).clamp_min(1e-8).log() - left.square().mean(dim=-1).clamp_min(1e-8).log()
    delay = (delays.argmax(dim=-1).float() - lag) / lag
    return torch.cat((bands, level[..., None], delay[..., None]), dim=-1)


class FootstepEvidence(nn.Module):
    def __init__(self, audio_width: int, hidden: int) -> None:
        super().__init__()
        self.context = nn.Parameter(torch.zeros(hidden))
        self.audio = nn.Sequential(nn.LayerNorm(audio_width), nn.Linear(audio_width, hidden), nn.GELU())
        self.temporal = nn.Sequential(
            nn.Conv1d(2 * hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, 3, padding=1),
            nn.GELU(),
        )
        self.activity = nn.Linear(3 * hidden, 1)

    @jaxtyped(typechecker=beartype)
    def features(self, audio: Float[Tensor, "batch bins feature"]) -> Float[Tensor, "batch hidden"]:
        context = self.context.expand(*audio.shape[:2], -1)
        timeline = self.temporal(torch.cat((context, self.audio(audio)), dim=-1).transpose(1, 2))
        return torch.cat((timeline.mean(dim=-1), timeline.amax(dim=-1), timeline[..., -1]), dim=-1)

    @jaxtyped(typechecker=beartype)
    def forward(self, audio: Float[Tensor, "batch bins feature"]) -> Float[Tensor, "batch"]:  # noqa: F821
        return self.activity(self.features(audio)).squeeze(-1)


class InspectionActor(nn.Module):
    def __init__(
        self,
        width: int,
        hidden: int,
        audio_width: int | None = None,
        waveform_width: int | None = None,
        footsteps: bool = False,
        reject_false_turns: bool = False,
        variable_turn_degrees: bool = False,
    ) -> None:
        super().__init__()
        self.observation = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden))
        self.forecast = nn.Linear(width, hidden, bias=False)
        self.command = nn.Linear(1, hidden, bias=False)
        self.action = nn.Embedding(3, hidden)
        self.turn = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 1))
        self.first_value = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 1))
        self.verdict = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2))
        self.cue = (
            nn.Sequential(
                nn.LayerNorm(audio_width),
                nn.Linear(audio_width, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 2),
            )
            if audio_width is not None
            else None
        )
        self.waveform_residual = (
            nn.Sequential(
                nn.Conv1d(waveform_width, hidden, 3, padding=1),
                nn.SiLU(),
                nn.Conv1d(hidden, 2, 3, padding=1),
            )
            if waveform_width is not None
            else None
        )
        if self.waveform_residual is not None:
            nn.init.zeros_(self.waveform_residual[-1].weight)
            nn.init.zeros_(self.waveform_residual[-1].bias)
        self.footsteps = FootstepEvidence(audio_width, hidden) if footsteps and audio_width is not None else None
        self.false_turn = (
            nn.Sequential(
                nn.LayerNorm(3 * hidden + 2 * waveform_width),
                nn.Linear(3 * hidden + 2 * waveform_width, hidden // 2),
                nn.SiLU(),
                nn.Linear(hidden // 2, 1),
            )
            if reject_false_turns and waveform_width is not None
            else None
        )
        self.turn_magnitude = (
            nn.Sequential(
                nn.LayerNorm(audio_width), nn.Linear(audio_width, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 1)
            )
            if variable_turn_degrees and audio_width is not None
            else None
        )

    @jaxtyped(typechecker=beartype)
    def footstep_scores(
        self,
        audio: Float[Tensor, "batch bins audio_feature"],
        spectrum: Float[Tensor, "batch bins spectrum_feature"],
    ) -> tuple[Float[Tensor, "batch"], Float[Tensor, "batch"]]:  # noqa: F821
        if self.footsteps is None:
            raise ValueError("The inspection policy has no footstep detector.")
        features = self.footsteps.features(audio)
        score = self.footsteps.activity(features).squeeze(-1)
        if self.false_turn is None:
            return score, torch.zeros_like(score)
        readings = torch.cat((features, spectrum.mean(dim=1), spectrum.amax(dim=1)), dim=-1)
        return score, self.false_turn(readings).squeeze(-1).sigmoid()

    @jaxtyped(typechecker=beartype)
    def angle_fraction(self, audio: Float[Tensor, "batch time audio_feature"]) -> Float[Tensor, "batch"]:  # noqa: F821
        if self.turn_magnitude is None:
            raise ValueError("The inspection policy uses one turn magnitude.")
        return self.turn_magnitude(audio.mean(dim=1)).squeeze(-1).sigmoid()

    @jaxtyped(typechecker=beartype)
    def cue_evidence(
        self,
        audio: Float[Tensor, "batch time audio_feature"],
        spectrum: Float[Tensor, "batch time acoustic_feature"] | None = None,
    ) -> tuple[Float[Tensor, "batch"], Float[Tensor, "batch"]]:  # noqa: F821
        if self.cue is None:
            raise ValueError("The actor has no temporal audio head.")
        evidence = self.cue(audio)
        if self.waveform_residual is not None:
            if spectrum is None:
                raise ValueError("Supply waveform features for the inspection policy.")
            evidence = evidence + self.waveform_residual(spectrum.transpose(1, 2)).transpose(1, 2)
        event, right = evidence.unbind(dim=-1)
        return event.amax(dim=1), (event.softmax(dim=1) * right).sum(dim=1)

    @jaxtyped(typechecker=beartype)
    def inspect(
        self,
        opening: Float[Tensor, "batch feature"],
        forecast: Float[Tensor, "batch 3 feature"],
        commands: Float[Tensor, "batch 3"],
    ) -> tuple[Float[Tensor, "batch 3"], Float[Tensor, "batch"]]:  # noqa: F821
        state = self.observation(opening)[:, None] + self.forecast(forecast) + self.action.weight
        state = state + self.command(commands[..., None])
        return self.turn(state).squeeze(-1), self.first_value(state.mean(dim=1)).squeeze(-1)

    @jaxtyped(typechecker=beartype)
    def confirm(
        self,
        opening: Float[Tensor, "batch feature"],
        after: Float[Tensor, "batch feature"],
        action: Integer[Tensor, "batch"],  # noqa: F821
    ) -> tuple[Float[Tensor, "batch"], Float[Tensor, "batch"]]:  # noqa: F821
        result = self.verdict(self.observation(opening) + self.observation(after) + self.action(action))
        return result[:, 0], result[:, 1]

    @jaxtyped(typechecker=beartype)
    def confirm_all(
        self,
        opening: Float[Tensor, "batch feature"],
        endpoints: Float[Tensor, "batch branch feature"],
    ) -> Float[Tensor, "batch branch"]:
        branches = endpoints.shape[1]
        actions = torch.arange(branches, device=endpoints.device).expand(len(opening), -1)
        logits = self.confirm(
            opening.repeat_interleave(branches, dim=0),
            endpoints.flatten(0, 1),
            actions.flatten(),
        )[0]
        return logits.reshape_as(actions)


class TransitionPredictor(nn.Module):

    def __init__(
        self,
        settings: TransitionModelConfig,
        context: int,
        video_width: int,
        audio_width: int,
        control_scales: tuple[float, ...],
    ) -> None:
        super().__init__()
        width = settings.width
        self.chunk = settings.chunk
        self.context = context
        camera = settings.camera
        self.camera = CameraRotation(settings.grid, tan(radians(camera.field_of_view) / 2)) if camera else None
        if camera is not None:
            self.overlap_residual = camera.overlap_residual
            self.uncovered_residual = camera.uncovered_residual
        self.register_buffer("control_scales", torch.tensor(control_scales), persistent=False)
        self.video = nn.Linear(video_width, width)
        self.audio = nn.Linear(audio_width, width, bias=False)
        self.controls = nn.Linear(len(control_scales) + 1, width, bias=False)
        self.observed_time = nn.Embedding(context, width)
        self.future_time = nn.Embedding(self.chunk, width)
        self.patch = nn.Embedding(settings.grid**2, width)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                width,
                settings.heads,
                3 * width,
                dropout=0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            settings.layers,
            norm=nn.LayerNorm(width),
        )
        self.video_delta = nn.Linear(width, video_width)
        self.audio_future = nn.Linear(width, audio_width)

    @classmethod
    def from_config(cls, settings: TransitionConfig, encoder: EncoderConfig) -> Self:
        return cls(
            settings.transition.model,
            encoder.context_frames,
            encoder.video_dimension,
            2 * encoder.audio_dimension,
            settings.fit.recorded_controls.axis_scales,
        )

    @classmethod
    def from_checkpoint(
        cls,
        fit: Path,
        settings: TransitionConfig,
        encoder: EncoderConfig,
        device: torch.device,
    ) -> Self:
        predictor = cls.from_config(settings, encoder).to(device).eval()
        load_model(predictor, fit / "transition.safetensors")
        return predictor

    def control_tokens(self, controls: Tensor) -> Tensor:
        known = controls[..., :1]
        values = torch.asinh(controls[..., 1:] / self.control_scales) * known
        return self.controls(torch.cat((known, values), dim=-1))

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        video: Float[Tensor, "batch history patch video_feature"],
        audio: Float[Tensor, "batch history audio_feature"],
        controls: Float[Tensor, "batch history axis"],
        future_controls: Float[Tensor, "batch chunk axis"],
        projection: ProjectedView | None = None,
    ) -> tuple[
        Float[Tensor, "batch chunk patch video_feature"],
        Float[Tensor, "batch chunk audio_feature"],
    ]:
        previous = video[:, -1]
        if projection is None and self.camera is not None:
            projection = self.camera(previous, future_controls)
        anchor = previous[:, None] if projection is None else projection.patches
        spatial = self.video(anchor) + self.patch.weight
        memory = (
            self.video(video.mean(dim=2))
            + self.audio(audio)
            + self.control_tokens(controls)
            + self.observed_time.weight
        )
        recent = (
            self.video(video[:, -self.chunk :]) + self.patch.weight + self.observed_time.weight[-self.chunk :, None]
        )
        memory = torch.cat((memory, recent.flatten(1, 2)), dim=1)
        action = self.control_tokens(future_controls) + self.future_time.weight[: future_controls.shape[1]]
        patch_queries = spatial + action[:, :, None]
        queries = torch.cat((action[:, :, None], patch_queries), dim=2)
        decoded = rearrange(
            self.decoder(
                rearrange(queries, "b t p d -> b (t p) d"),
                memory,
                tgt_mask=self.frame_mask(queries),
            ),
            "b (t p) d -> b t p d",
            t=queries.shape[1],
        )
        residual = self.video_delta(decoded[:, :, 1:])
        if projection is not None:
            limit = torch.where(projection.overlap, self.overlap_residual, self.uncovered_residual)
            residual = residual.tanh() * limit
        return anchor + residual, self.audio_future(decoded[:, :, 0])

    def frame_mask(self, queries: Tensor) -> Tensor:
        frames = torch.arange(queries.shape[1], device=queries.device).repeat_interleave(queries.shape[2])
        return frames[:, None] < frames[None]

    def rollout(self, video: Tensor, audio: Tensor, controls: Tensor, future_controls: Tensor) -> tuple[Tensor, Tensor]:
        if future_controls.shape[1] == 0:
            raise ValueError("Supply at least one future action.")
        futures = []
        sounds = []
        projections = self.camera(video[:, -1], future_controls) if self.camera is not None else None
        for start in range(0, future_controls.shape[1], self.chunk):
            steps = slice(start, start + self.chunk)
            chunk = future_controls[:, steps]
            # Use the observed view for every projection to avoid repeatedly interpolating the same patches.
            views = (
                ProjectedView(projections.patches[:, steps], projections.overlap[:, steps])
                if projections is not None
                else None
            )
            predicted, hearing = self(video, audio, controls, chunk, views)
            futures.append(predicted)
            sounds.append(hearing)
            video, audio, controls = (
                torch.cat((past, future), dim=1)[:, -self.context :]
                for past, future in (
                    (video, predicted),
                    (audio, hearing),
                    (controls, chunk),
                )
            )
        return torch.cat(futures, dim=1), torch.cat(sounds, dim=1)


class InspectionPolicy:
    def __init__(
        self,
        directory: Path,
        settings: TransitionConfig,
        encoder: EncoderConfig,
        device: torch.device,
    ) -> None:
        self.settings, self.encoder = settings, encoder
        self.predictor = TransitionPredictor.from_checkpoint(directory, settings, encoder, device)
        path = directory / "one-policy"
        params = PanoramaPolicyConfig.model_validate_json((path / "policy-config.json").read_text())
        self.audio_bins = params.audio_bins
        self.turn_threshold = params.turn_threshold
        self.footstep_threshold = params.footstep_threshold
        self.false_turn_threshold = params.false_turn_threshold
        self.maximum_turn_degrees = params.maximum_turn_degrees
        self.turn_view_offset = params.turn_view_offset_degrees
        features = 4 * encoder.video_dimension + 2 * encoder.audio_dimension
        audio_width = encoder.audio_channels * encoder.audio_dimension if self.audio_bins is not None else None
        self.actor = (
            InspectionActor(
                features,
                params.hidden,
                audio_width,
                params.waveform_features,
                footsteps=params.footstep_threshold is not None,
                reject_false_turns=params.false_turn_threshold is not None,
                variable_turn_degrees=params.maximum_turn_degrees is not None,
            )
            .to(device)
            .eval()
        )
        load_model(self.actor, path / "inspection-policy.safetensors")

    @torch.inference_mode()
    @jaxtyped(typechecker=beartype)
    def choose(
        self,
        video: Float[Tensor, "1 context patch video_feature"],
        audio: Float[Tensor, "1 context audio_feature"],
        steps: int,
        waveform: Float[Tensor, "1 2 samples"] | None = None,
    ) -> tuple[Float[Tensor, "1 future control"], int]:
        predictor = self.predictor
        settings = self.settings
        if video.shape[1] != predictor.context:
            raise ValueError(f"The inspection policy requires {predictor.context} observed steps.")
        hearing = audio[..., : 2 * self.encoder.audio_dimension].float()
        pooled = pool_grid(video.float(), settings.transition.model.grid)
        angle = pooled.new_tensor(settings.data.evaluation_turn_degrees)
        minimum, maximum = settings.data.training_turn_degrees
        if self.actor.turn_magnitude is not None:
            upper = self.maximum_turn_degrees or maximum
            lower = min(minimum, upper)
            estimate = lower + (upper - lower) * self.actor.angle_fraction(audio.float()).squeeze(0)
            angle = (estimate - self.turn_view_offset).clamp_min(lower)
        commands = pooled.new_tensor([-1, 0, 1]) * angle
        history = pooled.new_zeros((len(commands), predictor.context, predictor.control_scales.numel() + 1))
        turns = pooled.new_tensor(settings.data.turn_steps)
        expanded = self.maximum_turn_degrees is not None and self.actor.turn_magnitude is not None
        if expanded:
            turns = (angle * turns / maximum).ceil().clamp_min(turns)
        horizon = max(steps, predictor.chunk)
        candidates = pooled.new_zeros((len(commands), horizon, history.shape[-1]))
        candidates[..., 0] = 1
        candidates[..., 1] = commands[:, None] / turns * (torch.arange(horizon, device=video.device) < turns)
        with torch.autocast(video.device.type, dtype=torch.bfloat16, enabled=video.is_cuda):
            future_video, future_audio = predictor(
                pooled.expand(len(commands), -1, -1, -1),
                hearing.expand(len(commands), -1, -1),
                history,
                candidates[:, : predictor.chunk],
            )
        opening = torch.cat(
            (
                pool_grid(pooled[:, -1], 2).flatten(1),
                hearing[:, -self.encoder.video_rate :].mean(dim=1),
            ),
            dim=-1,
        )
        forecasts = torch.cat(
            (
                pool_grid(future_video[:, -1], 2).flatten(1),
                future_audio.float().mean(dim=1),
            ),
            dim=-1,
        )
        inspected_turns = commands
        if expanded:
            inspected_turns = candidates[:, : predictor.chunk, 1].sum(dim=1)
        logits = self.actor.inspect(opening, forecasts[None], inspected_turns[None] / maximum)[0]
        if self.audio_bins is None:
            selected = int(logits.argmax(dim=-1).item())
        else:
            bins = functional.adaptive_avg_pool1d(audio.float().transpose(1, 2), self.audio_bins).transpose(1, 2)
            if self.actor.waveform_residual is None:
                event, right = self.actor.cue_evidence(bins)
                evidence = torch.stack(
                    (
                        event + functional.logsigmoid(-right),
                        torch.zeros_like(event),
                        event + functional.logsigmoid(right),
                    ),
                    dim=-1,
                )
                selected = int((logits + evidence).argmax(dim=-1).item())
            else:
                if waveform is None:
                    raise ValueError("Supply the observed stereo waveform to the inspection policy.")
                spectrum = spectrum_features(waveform, self.audio_bins)
                event, right = self.actor.cue_evidence(bins, spectrum)
                turn = event > self.turn_threshold
                if self.footstep_threshold is not None:
                    step, penalty = self.actor.footstep_scores(bins, spectrum)
                    heard_steps = step > self.footstep_threshold
                    if self.false_turn_threshold is not None:
                        heard_steps = heard_steps & (penalty < self.false_turn_threshold)
                    turn = turn | heard_steps
                # A forecast can break a tie when the audio does not give a clear bearing.
                bearing = right + (logits[:, 2] - logits[:, 0]).tanh()
                selected = int(torch.where(turn, 2 * (bearing > 0).long(), 1).item())
        return candidates[selected : selected + 1, :steps], int(commands[selected].sign().item())
