from enum import StrEnum
import numpy as np
import torch
from beartype import beartype
from jaxtyping import Float16, Shaped, jaxtyped
from pyarrow import Table
from torch import Tensor
from torch.nn.functional import pad
from SpeakUp.models.encoders import JointEncoder


class GameButton(StrEnum):
    FORWARD = "forward"
    BACK = "back"
    LEFT = "move_left"
    RIGHT = "move_right"
    JUMP = "jump"
    DUCK = "duck"
    WALK = "speed"
    PRIMARY = "attack"
    SECONDARY = "attack2"
    RELOAD = "reload"
    INSPECT = "look_at_weapon"
    USE = "use"


@torch.no_grad()
@jaxtyped(typechecker=beartype)
def encode_latents(
    frames: Shaped[Tensor, "batch frames channel height width"],
    waveform: Shaped[Tensor, "batch input_channel samples"],
    encoder: JointEncoder,
) -> tuple[
    Float16[Tensor, "batch video_steps patch video_feature"], Float16[Tensor, "batch audio_steps audio_feature"]
]:
    with torch.autocast(frames.device.type, dtype=torch.bfloat16):
        return encoder.encode_video(frames).half(), encoder.encode_audio(waveform).half()


@jaxtyped(typechecker=beartype)
def stage2_controls(
    controls: Shaped[Tensor, "*batch axes"], width: int, known: bool
) -> Shaped[Tensor, "*batch packed_axes"]:
    padding = width - controls.shape[-1]
    if padding < 0:
        raise ValueError(f"Expected at most {width} control axes, got {controls.shape[-1]}.")
    packed = pad(controls, (1, padding))
    packed[..., 0] = known
    return packed


def pack_game_actions(rotation: Tensor, buttons: Tensor) -> Tensor:
    forward = buttons[..., 0] - buttons[..., 1]
    lateral = buttons[..., 3] - buttons[..., 2]
    return torch.cat((rotation, torch.stack((forward, lateral), dim=-1)), dim=-1)


def game_controls(ticks: Table, start: float, frames: int, rate: int, minimum_ticks: int) -> Tensor | None:
    bins = np.floor((ticks["t"].to_numpy() - start) * rate).astype(np.int64)
    indices = np.flatnonzero((bins >= 0) & (bins < frames))
    selected = bins[indices]
    counts = np.bincount(selected, minlength=frames)
    if np.any(counts < minimum_ticks) or not ticks["is_alive"].to_numpy()[indices].all():
        return None
    held_keys = ticks["active"].take(indices).to_pylist()
    names = tuple(GameButton)
    inputs = np.asarray([[name in active for name in names] for active in held_keys], dtype=np.float32)
    horizontal = -((ticks["delta_yaw"].to_numpy()[indices] + 180) % 360 - 180)
    vertical = ticks["delta_pitch"].to_numpy()[indices]
    rotation = np.zeros((frames, 2), dtype=np.float32)
    buttons = np.zeros((frames, len(names)), dtype=np.float32)
    np.add.at(rotation, selected, np.stack((horizontal, vertical), axis=-1))
    np.add.at(buttons, selected, inputs)
    buttons /= counts[:, None]
    return pack_game_actions(torch.from_numpy(rotation), torch.from_numpy(buttons))
