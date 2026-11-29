import argparse
from bisect import bisect_right
from pathlib import Path
import pandas
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from configs.loading import load_run_settings
from data.clips import WindowDataset, WorldModelDataset, build_dataset, build_evaluation_datasets, key_examples
from data.control_types import ControlLayout
from models.joint_encoder import JointEncoder
from training.training_types import PretrainConfig


class CachedClipDataset(Dataset):
    def __init__(self, directory: Path, clips: int | None = None) -> None:
        self.shards = sorted(directory.glob("shard_*.safetensors"))
        assert self.shards, f"No latent shards in {directory}"
        self.lengths = [self.rows(shard) for shard in self.shards]
        self.starts = [sum(self.lengths[:index]) for index in range(len(self.lengths))]
        assert [
            int(shard.stem.removeprefix("shard_")) for shard in self.shards
        ] == self.starts, f"Latent shards in {directory} are not (C) contiguous"
        self.total = sum(self.lengths) if clips is None else min(clips, sum(self.lengths))
        self.handles: dict[int, safe_open] = {}

    def rows(self, shard: Path) -> int:
        with safe_open(str(shard), "pt") as handle:
            return handle.get_slice("video").get_shape()[0]

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """
        lookup using bisect is O(log n)
        regardless, this is still a "grid" of shardsxidx which we open via safetensors' safe open

        """
        shard = bisect_right(self.starts, index) - 1
        row = index - self.starts[shard]
        if shard not in self.handles:
            self.handles[shard] = safe_open(str(self.shards[shard]), "pt")
        handle = self.handles[shard]
        return {
            "video": handle.get_slice("video")[row],
            "audio": handle.get_slice("audio")[row],
            "actions": handle.get_slice("actions")[row].float(),
            "action_present": handle.get_slice("action_present")[row].long(),
        }


class InterleavedClipDataset(Dataset):
    def __init__(self, base: Dataset, extra: Dataset, period: int) -> None:
        assert period >= 2 and len(extra) > 0
        self.base = base
        self.extra = extra
        self.period = period
        self.total = len(base) // (period - 1) * period

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        block, offset = divmod(index, self.period)
        if offset == self.period - 1:
            return self.extra[block % len(self.extra)]
        return self.base[block * (self.period - 1) + offset]


@torch.no_grad()
def write_shards(
    dataset: WorldModelDataset,
    encoder: JointEncoder,
    directory: Path,
    start: int,
    count: int,
    shard_clips: int,
    batch_size: int,
    workers: int,
    device: torch.device,
    swap_channels: bool,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for shard_start in range(start, min(start + count, len(dataset)), shard_clips):
        path = directory / f"shard_{shard_start:08d}.safetensors"
        if path.exists():
            continue
        indices = range(shard_start, min(shard_start + shard_clips, start + count, len(dataset)))
        parts: dict[str, list[Tensor]] = {"video": [], "audio": [], "actions": [], "action_present": []}
        for batch in DataLoader(Subset(dataset, indices), batch_size=batch_size, num_workers=workers):
            waveform = batch["waveform"]
            if swap_channels:
                waveform = waveform[:, [1, 0, *range(2, waveform.shape[1])]]
            video, audio = encoder.encode(batch["frames"].to(device), waveform.to(device))
            parts["video"].append(video.to(torch.bfloat16).cpu())
            parts["audio"].append(audio.to(torch.bfloat16).cpu())
            parts["actions"].append(batch["actions"].to(torch.float16))
            parts["action_present"].append(batch["action_present"].to(torch.int8))
        partial = path.with_suffix(".part")
        save_file(
            {name: torch.cat(values).contiguous() for name, values in parts.items()},
            str(partial),
        )
        partial.rename(path)
        print(f"wrote {path} ({len(indices)} clips)", flush=True)


def main(
    config_path: Path,
    split: str,
    start: int,
    count: int,
    windows: Path | None,
    source: str,
    per_label: int,
    labels: list[str],
    swap_channels: bool,
    overrides: list[str],
) -> None:
    config = PretrainConfig.model_validate(load_run_settings(config_path, overrides))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder_config = config.encoder.resolve(bfloat16=config.trainer.precision == "bf16")
    encoder = JointEncoder(encoder_config, device).eval()
    assert config.data.latent_cache is not None
    output = Path(config.data.latent_cache)
    layout = ControlLayout()
    settings = {
        "shard_clips": 1024,
        "batch_size": 32,
        "workers": config.data.workers,
        "device": device,
        "swap_channels": swap_channels,
    }
    if windows is not None:
        table = pandas.read_parquet(windows)
        table = table[table.label.isin(labels)]
        cue_root = output / ("cues" if split == "validation" else f"cues_{split}")
        for label, group in table.groupby("label"):
            chosen = group.sample(n=min(len(group), per_label), random_state=config.data.seed).sort_values("media_id")
            window_config = config.data.model_copy(update={"mirror_probability": 0.0})
            examples = key_examples(source, config.data.sources[source], chosen.media_id.tolist())
            arguments = (window_config, encoder_config, config.encoder.total_frames, layout)
            readable = WindowDataset(examples, chosen.start.tolist(), *arguments).readable()
            chosen = chosen[readable]
            print(f"{label}: {len(chosen)} of {len(readable)} windows readable", flush=True)
            examples = [example for index, example in enumerate(examples) if readable[index]]
            dataset = WindowDataset(examples, chosen.start.tolist(), *arguments)
            directory = cue_root / (f"{source}_{label}_swapped" if swap_channels else f"{source}_{label}")
            write_shards(dataset, encoder, directory, 0, len(dataset), **settings)
            chosen.to_parquet(directory / "windows.parquet", index=False)
        return
    if split == "train":
        dataset = build_dataset(config.data, encoder_config, config.encoder.total_frames, layout)
        write_shards(
            dataset,
            encoder,
            output / "train",
            start,
            count,
            **settings,
        )
        return
    for name, dataset in build_evaluation_datasets(
        config.data, split, encoder_config, config.encoder.total_frames, layout
    ).items():
        write_shards(
            dataset,
            encoder,
            output / split / name,
            0,
            len(dataset),
            **settings,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="train")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1 << 40)
    parser.add_argument("--windows", type=Path)
    parser.add_argument("--source", default="opencs2")
    parser.add_argument("--per-label", type=int, default=512)
    parser.add_argument("--labels", nargs="+", default=["cue", "silent", "none"])
    parser.add_argument("--swap-channels", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    main(
        args.config,
        args.split,
        args.start,
        args.count,
        args.windows,
        args.source,
        args.per_label,
        args.labels,
        args.swap_channels,
        args.overrides,
    )
