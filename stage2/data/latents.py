from bisect import bisect_right
from pathlib import Path
import numpy as np
import torch
from beartype import beartype
from jaxtyping import Float16, Shaped, jaxtyped
from pyarrow import Table
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor
from torch.nn.functional import pad
from torch.utils.data import Dataset
from models.encoders import JointEncoder
from stage2.configs.policy import GameButton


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


@torch.inference_mode()
def encode_controlled_clip(
    clip: dict[str, Tensor], actions: Tensor, encoder: JointEncoder, device: torch.device
) -> dict[str, Tensor]:
    video, audio = encode_latents(clip["frames"][None].to(device), clip["waveform"][None].to(device), encoder)
    return {"video": video.cpu(), "audio": audio.cpu(), "actions": actions[None]}


class LatentCacheDataset(Dataset):

    def __init__(self, directory: Path, clips: int | None = None) -> None:
        self.shards = sorted(directory.glob("shard_*.safetensors"))
        assert self.shards, f"no latent shards in {directory}"
        self.starts = [int(shard.stem.removeprefix("shard_")) for shard in self.shards]
        with safe_open(str(self.shards[-1]), "pt") as handle:
            total = self.starts[-1] + handle.get_slice("video").get_shape()[0]
        self.total = total if clips is None else min(clips, total)
        self.handles: dict[int, safe_open] = {}

    def __len__(self) -> int:
        return self.total

    def read_tensor(self, index: int, name: str, steps: slice = slice(None)) -> Tensor:
        shard = bisect_right(self.starts, index) - 1
        if shard not in self.handles:
            self.handles[shard] = safe_open(str(self.shards[shard]), "pt")
        handle = self.handles[shard]
        return handle.get_slice(name)[index - self.starts[shard], steps]

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {name: self.read_tensor(index, name) for name in ("video", "audio", "actions")}


class LatentShardWriter:

    def __init__(self, directory: Path, shard_rows: int = 12) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True)
        self.shard_rows = shard_rows
        self.rows = 0
        self.written = 0
        self.pending: list[dict[str, Tensor]] = []

    def append(self, values: dict[str, Tensor]) -> None:
        count = len(values["video"])
        if self.rows + count > self.shard_rows:
            self.flush()
        self.pending.append(values)
        self.rows += count

    def flush(self) -> None:
        if not self.pending:
            return
        batch = {name: torch.cat([part[name] for part in self.pending]) for name in self.pending[0]}
        destination = self.directory / f"shard_{self.written:06d}.safetensors"
        temporary = destination.with_suffix(".partial")
        save_file(batch, temporary)
        temporary.replace(destination)
        self.written += self.rows
        self.pending.clear()
        self.rows = 0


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


def pack_game_actions(rotation: Tensor, buttons: Tensor, full_buttons: bool) -> Tensor:
    forward = buttons[..., 0] - buttons[..., 1]
    lateral = buttons[..., 3] - buttons[..., 2]
    motion = torch.cat((rotation, torch.stack((forward, lateral), dim=-1)), dim=-1)
    return torch.cat((motion, buttons), dim=-1) if full_buttons else motion


def game_controls(
    ticks: Table, start: float, frames: int, rate: int, minimum_ticks: int, full_buttons: bool = False
) -> Tensor | None:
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
    return pack_game_actions(torch.from_numpy(rotation), torch.from_numpy(buttons), full_buttons)
