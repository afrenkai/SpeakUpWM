from pathlib import Path
import pandas
import torch
from torch import Tensor
from torch.utils.data import Dataset
from data.clips import WindowDataset, key_examples
from data.control_types import ControlLayout
from data.latent_cache import CachedClipDataset
from models.encoder_types import FrozenEncoderConfig
from models.joint_encoder import JointEncoder
from training.training_types import PretrainConfig


class EncodedWindowDataset(Dataset):
    def __init__(self, windows: WindowDataset, encoder: JointEncoder, swap_channels: bool) -> None:
        self.windows = windows
        self.encoder = encoder
        self.swap_channels = swap_channels
        self.device = next(encoder.parameters()).device

    def __len__(self) -> int:
        return len(self.windows)

    @torch.no_grad()
    def __getitem__(self, index: int) -> dict[str, Tensor]:
        sample = self.windows[index]
        waveform = sample["waveform"]
        if self.swap_channels:
            waveform = waveform[[1, 0, *range(2, waveform.shape[0])]]
        video, audio = self.encoder.encode(sample["frames"][None].to(self.device), waveform[None].to(self.device))
        return {
            "video": video[0],
            "audio": audio[0],
            "actions": sample["actions"],
            "action_present": sample["action_present"],
        }


def is_stream(source: Path) -> bool:
    return ".parquet:" in source.name


def source_name(source: Path) -> str:
    if not is_stream(source):
        return source.name
    file_name, label = source.name.rsplit(":", 1)
    return f"{file_name.removesuffix('.parquet')}_{label.replace('.', '_')}"


def stream_windows(
    source: Path, config: PretrainConfig, encoder_config: FrozenEncoderConfig
) -> tuple[WindowDataset, pandas.DataFrame]:
    file_name, label = source.name.rsplit(":", 1)
    table = pandas.read_parquet(source.parent / file_name)
    kind, separator, cue = label.partition(".")
    table = table[(table.label == kind) & ((table.cue == cue) | (separator == ""))].reset_index(drop=True)
    data_config = config.data.model_copy(update={"mirror_probability": 0.0})
    arguments = (data_config, encoder_config, config.encoder.total_frames, ControlLayout())
    examples = key_examples("opencs2", config.data.sources["opencs2"], table.media_id.tolist())
    readable = WindowDataset(examples, table.start.tolist(), *arguments).readable()
    table = table[readable].reset_index(drop=True)
    examples = [example for index, example in enumerate(examples) if readable[index]]
    print(f"{source_name(source)}: {len(table)} of {len(readable)} windows readable", flush=True)
    return WindowDataset(examples, table.start.tolist(), *arguments), table


def open_source(
    source: Path,
    config: PretrainConfig,
    encoder_config: FrozenEncoderConfig,
    encoder: JointEncoder | None,
) -> tuple[Dataset, Dataset | None, pandas.DataFrame]:
    if not is_stream(source):
        swapped = source.parent / f"{source.name}_swapped"
        return (
            CachedClipDataset(source),
            CachedClipDataset(swapped) if swapped.exists() else None,
            pandas.read_parquet(source / "windows.parquet"),
        )
    assert encoder is not None, "streaming windows needs the frozen encoder"
    windows, table = stream_windows(source, config, encoder_config)
    return EncodedWindowDataset(windows, encoder, False), EncodedWindowDataset(windows, encoder, True), table
