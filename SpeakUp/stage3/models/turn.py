from pathlib import Path
from typing import Self
import torch
from beartype import beartype
from einops import rearrange, reduce, repeat
from jaxtyping import Float, jaxtyped
from safetensors import safe_open
from safetensors.torch import load_model
from torch import Tensor, nn
from SpeakUp.configs.stage_2.stage_2_schema import StageTwoConfig
from SpeakUp.configs.stage_3.stage_3_schema import PolicyConfig, PolicyRun
from SpeakUp.models.schema import EncoderConfig
from SpeakUp.models.speakup import SpeakUp
from SpeakUp.models.world_model import sample_flow


@torch.no_grad()
@jaxtyped(typechecker=beartype)
def preview_turns(
    model: SpeakUp,
    video: Float[Tensor, "scene context patch feature"],
    audio: Float[Tensor, "scene context sound"],
    settings: StageTwoConfig,
    generator: torch.Generator,
) -> Float[Tensor, "scene 3 patch feature"]:
    data = settings.data
    controls = model.predictor.control_settings
    assert controls is not None
    width = int(controls.validity_flag) + controls.buttons + len(controls.axis_scales)
    actions = video.new_zeros(len(video), 3, data.forecast_steps, width)
    history = video.new_zeros(len(video), video.shape[1], width)
    if controls.validity_flag:
        actions[..., 0] = 1
        history[..., 0] = 1
    yaw = video.new_tensor([-1, 0, 1]) * data.evaluation_turn_degrees / data.turn_steps
    actions[:, :, : data.turn_steps, int(controls.validity_flag) + controls.buttons] = yaw[:, None]

    def shared_noise(features: Tensor) -> Tensor:
        noise = torch.randn(
            len(video), data.forecast_steps, *features.shape[2:], generator=generator, device=video.device
        )
        return repeat(noise, "scene ... -> (scene turn) ...", turn=3)

    with torch.autocast(video.device.type, dtype=torch.bfloat16, enabled=video.is_cuda):
        predictions = sample_flow(
            model.predictor,
            shared_noise(video),
            shared_noise(audio),
            video.repeat_interleave(3, dim=0),
            model.mask_context_audio(audio).repeat_interleave(3, dim=0),
            settings.evaluation.euler_steps,
            model.objective_config.time_shift,
            target_controls=rearrange(actions, "scene turn ... -> (scene turn) ..."),
            context_controls=history.repeat_interleave(3, dim=0),
            audio_time_shift=model.objective_config.audio_time_shift,
        )[0]
    return rearrange(predictions[:, data.turn_steps - 1], "(scene turn) ... -> scene turn ...", turn=3)


class TurnActor(nn.Module):
    @classmethod
    def from_checkpoint(cls, weights: Path, encoder: EncoderConfig) -> tuple[Self, PolicyRun]:
        with safe_open(weights, framework="pt") as checkpoint:
            config = (checkpoint.metadata() or {}).get("config")
        if config is None:
            config = weights.with_name("config.json").read_text()
        settings = PolicyRun.model_validate_json(config)
        actor = cls(encoder, settings.policy)
        load_model(actor, weights)
        return actor.eval(), settings

    def __init__(self, encoder: EncoderConfig, settings: PolicyConfig) -> None:
        super().__init__()
        hidden = settings.hidden_size
        self.history = settings.history_steps
        self.sound = nn.Linear(encoder.audio_channels * encoder.audio_dimension, hidden)
        self.vision = nn.Linear(encoder.video_dimension, hidden, bias=False)
        self.readout = nn.Sequential(
            nn.LayerNorm(hidden * 5), nn.Linear(hidden * 5, hidden), nn.SiLU(), nn.Linear(hidden, 1)
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        video: Float[Tensor, "scene context patch feature"],
        audio: Float[Tensor, "scene context sound"],
        previews: Float[Tensor, "scene 3 patch feature"] | None,
    ) -> Float[Tensor, "scene"]:  # noqa: F821
        sound = self.sound(reduce(audio[:, -self.history :], "scene time sound -> scene sound", "mean"))
        opening = self.vision(video[:, -1].mean(dim=1))
        if previews is None:
            changes = opening.new_zeros(len(video), 3 * opening.shape[-1])
        else:
            delta = previews - video[:, -1:]
            changes = rearrange(self.vision(delta.mean(dim=2)), "scene turn hidden -> scene (turn hidden)")
        return self.readout(torch.cat((sound, opening, changes), dim=-1)).squeeze(-1)
