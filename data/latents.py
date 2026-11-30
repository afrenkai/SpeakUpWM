from bisect import bisect_right
from pathlib import Path
import pandas
import torch
from safetensors import safe_open
from torch import Tensor
from torch.utils.data import Dataset
from configs.schema import DatasetConfig
from data.clips import ClipDataset, key_examples
from models.encoders import JointEncoder


class LatentCacheDataset(Dataset):
    """Read cached video, audio, and action tensors by clip index.

    Each shard filename contains the first clip index in that shard.
    Open a shard only when a clip in that shard is requested.
    """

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

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        shard = bisect_right(self.starts, index) - 1
        if shard not in self.handles:
            self.handles[shard] = safe_open(str(self.shards[shard]), "pt")
        handle = self.handles[shard]
        row = index - self.starts[shard]
        return {name: handle.get_slice(name)[row] for name in ("video", "audio", "actions")}


class EventWindowDataset(Dataset):
    """Encode fixed event windows, with an optional left and right audio swap."""

    def __init__(self, clips: ClipDataset, starts: list[float], encoder: JointEncoder, swap_channels: bool) -> None:
        self.clips, self.starts, self.encoder, self.swap_channels = clips, starts, encoder, swap_channels

    def __len__(self) -> int:
        return len(self.starts)

    @torch.no_grad()
    def __getitem__(self, index: int) -> dict[str, Tensor]:
        sample = self.clips.sample(self.clips.examples[index], self.clips.generator(index), self.starts[index])
        assert sample is not None, f"window {index} of {self.clips.examples[index].media_path} is unreadable"
        device = next(self.encoder.parameters()).device
        waveform = sample["waveform"]
        if self.swap_channels:
            waveform = waveform[[1, 0, *range(2, waveform.shape[0])]]
        video = self.encoder.encode_video(sample["frames"][None].to(device))
        audio = self.encoder.encode_audio(waveform[None].to(device))
        return {"video": video[0], "audio": audio[0]}


def open_event_source(
    source: Path, data: DatasetConfig, encoder: JointEncoder
) -> tuple[str, Dataset, Dataset | None, pandas.DataFrame]:
    """Open event windows and their row-aligned metadata for the turn probe.

    A cache directory needs a windows.parquet file. A sibling directory
    with the _swapped suffix can supply swapped audio latents.
    Use file.parquet:label or file.parquet:label.cue to decode OpenCS2 windows.
    Remove unreadable windows from the dataset and its metadata.
    """
    if ".parquet:" not in source.name:
        swapped = source.parent / f"{source.name}_swapped"
        cached = LatentCacheDataset(swapped) if swapped.exists() else None
        return source.name, LatentCacheDataset(source), cached, pandas.read_parquet(source / "windows.parquet")
    file_name, label = source.name.rsplit(":", 1)
    table = pandas.read_parquet(source.parent / file_name)
    kind, separator, cue = label.partition(".")
    table = table[(table.label == kind) & ((table.cue == cue) | (separator == ""))].reset_index(drop=True)
    examples = key_examples("opencs2", data.sources["opencs2"], table.media_id.tolist())
    data = data.model_copy(update={"mirror_probability": 0.0})
    clips = ClipDataset(examples, data, encoder.config)
    starts = table.start.tolist()
    readable = [
        clips.sample(example, torch.Generator(), starts[index]) is not None for index, example in enumerate(examples)
    ]
    table = table[readable].reset_index(drop=True)
    clips.examples = [example for index, example in enumerate(examples) if readable[index]]
    name = f"{file_name.removesuffix('.parquet')}_{label.replace('.', '_')}"
    starts = table.start.tolist()
    return (
        name,
        EventWindowDataset(clips, starts, encoder, False),
        EventWindowDataset(clips, starts, encoder, True),
        table,
    )
