import argparse
from pathlib import Path
import pandas
import torch
from torch.utils.data import DataLoader, Dataset
from configs.loading import load_run_settings
from data.clips import WindowDataset, key_examples
from data.control_types import ControlLayout
from training.training_types import PretrainConfig


class ReadableWindows(Dataset):
    def __init__(self, windows: WindowDataset) -> None:
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> bool:
        return self.windows.sample(index, torch.Generator(), self.windows.starts[index]) is not None


def main(config_path: Path, windows: Path, output: Path, labels: list[str], workers: int) -> None:
    config = PretrainConfig.model_validate(load_run_settings(config_path, []))
    encoder = config.encoder.resolve(bfloat16=False)
    table = pandas.read_parquet(windows)
    table = table[table.label.isin(labels)].reset_index(drop=True)
    dataset = WindowDataset(
        key_examples("opencs2", config.data.sources["opencs2"], table.media_id.tolist()),
        table.start.tolist(),
        config.data.model_copy(update={"mirror_probability": 0.0}),
        encoder,
        config.encoder.total_frames,
        ControlLayout(),
    )
    readable = []
    for index, flag in enumerate(DataLoader(ReadableWindows(dataset), batch_size=None, num_workers=workers)):
        readable.append(bool(flag))
        if index % 1000 == 0:
            print(f"{index}/{len(dataset)} readable {sum(readable)}", flush=True)
    kept = table[readable]
    print(kept.groupby(["label", "cue"]).size().to_string(), flush=True)
    kept.to_parquet(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("windows", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--labels", nargs="+", default=["cue"])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    main(args.config, args.windows, args.output, args.labels, args.workers)
