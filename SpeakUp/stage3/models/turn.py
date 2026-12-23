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
    policy: StageTwoConfig,
    generator: torch.Generator,
) -> Float[Tensor, "scene 3 patch feature"]:
    """
    Predict the final view for left, hold and right.

    Use the last frame of the turn even when the forecast extends beyond it. All three branches start
    from the same noise and differ only in their future controls.

    @param: model - Action-conditioned world model. (SpeakUp)
    @param: video - Observed patch features. (Tensor)
    @param: audio - Observed audio features. (Tensor)
    @param: policy - Turn geometry, control layout and integration settings. (StageTwoConfig)
    @param: generator - Random generator for the shared forecast noise. (torch.Generator)

    Returns:
        Tensor - Endpoint patch grids ordered left, hold and right for every scene.
    """
    data = policy.data
    controls = model.predictor.control_settings
    assert controls is not None
    width = int(controls.validity_flag) + controls.buttons + len(controls.axis_scales)
    actions = video.new_zeros(len(video), 3, data.forecast_steps, width)
    history = video.new_zeros(len(video), video.shape[1], width)
    if controls.validity_flag:
        actions[..., 0] = 1
        history[..., 0] = 1
    # Controls store angular increments. Split the desired endpoint angle across the moving frames.
    yaw = video.new_tensor([-1, 0, 1]) * data.evaluation_turn_degrees / data.turn_steps
    actions[:, :, : data.turn_steps, int(controls.validity_flag) + controls.buttons] = yaw[:, None]

    def shared_noise(features: Tensor) -> Tensor:
        """
        Draw noise independently for each scene and repeat it for that scene's three turns.

        @param: features - Observations defining the forecast feature shape. (Tensor)

        Returns:
            Tensor - One noise sample per scene repeated across its three turns.
        """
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
            policy.evaluation.euler_steps,
            model.objective_config.time_shift,
            target_controls=rearrange(actions, "scene turn ... -> (scene turn) ..."),
            context_controls=history.repeat_interleave(3, dim=0),
            audio_time_shift=model.objective_config.audio_time_shift,
        )[0]
    return rearrange(predictions[:, data.turn_steps - 1], "(scene turn) ... -> scene turn ...", turn=3)


class TurnActor(nn.Module):
    """Predict a single turn score from recent sound, the last image and optional previews.

    Each preview contributes its change from the last observed patch grid. The actor can still run without
    previews, which allows a direct comparison using just the opening.
    """

    @classmethod
    def from_checkpoint(cls, weights: Path, encoder: EncoderConfig) -> tuple[Self, PolicyRun]:
        """
        Load the actor and its saved settings.

        @param: weights - Actor weight file. (Path)
        @param: encoder - Encoder dimensions used by the world model. (EncoderConfig)

        Returns:
            tuple[Self, PolicyRun] - Restored actor and saved policy run configuration.
        """
        with safe_open(weights, framework="pt") as checkpoint:
            config = (checkpoint.metadata() or {}).get("config")
        if config is None:
            config = weights.with_name("config.json").read_text()
        policy = PolicyRun.model_validate_json(config)
        actor = cls(encoder, policy.policy)
        load_model(actor, weights)
        return actor.eval(), policy

    def __init__(self, encoder: EncoderConfig, policy: PolicyConfig) -> None:
        """
        Build the input projections and readout.

        @param: encoder - Video and sound feature dimensions. (EncoderConfig)
        @param: policy - Actor architecture and audio history settings. (PolicyConfig)

        Returns:
            None
        """
        super().__init__()
        hidden = policy.hidden_size
        self.history = policy.history_steps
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
        """
        Return one unbounded score per scene.

        The caller applies tanh and scales by the maximum turn in degrees. If previews are missing, the
        actor receives zeros for all three visual changes.

        @param: video - Observed patch vectors. (Tensor)
        @param: audio - Sound features ending at the observation cutoff. (Tensor)
        @param: previews - Optional left, hold and right endpoint features. (Tensor | None)

        Returns:
            Tensor - Raw camera score per scene before conversion to degrees.
        """
        sound = self.sound(reduce(audio[:, -self.history :], "scene time sound -> scene sound", "mean"))
        opening = self.vision(video[:, -1].mean(dim=1))
        if previews is None:
            changes = opening.new_zeros(len(video), 3 * opening.shape[-1])
        else:
            delta = previews - video[:, -1:]
            changes = rearrange(self.vision(delta.mean(dim=2)), "scene turn hidden -> scene (turn hidden)")
        return self.readout(torch.cat((sound, opening, changes), dim=-1)).squeeze(-1)
