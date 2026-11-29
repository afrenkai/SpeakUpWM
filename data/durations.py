import argparse
from pathlib import Path
import fsspec
import pandas
from torch.utils.data import DataLoader, Dataset
from configs.loading import load_run_settings
from data.clips import WorldModelDataset, example_bounds, has_split, key_examples
from data.control_types import ControlLayout
from training.training_types import PretrainConfig


class ExampleDurations(Dataset):
    def __init__(self, dataset: WorldModelDataset, count: int) -> None:
        self.dataset = dataset
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> float:
        return example_bounds(self.dataset, index)


def main(config_path: Path, output: Path, split: str, workers: int) -> None:
    config = PretrainConfig.model_validate(load_run_settings(config_path, []))
    encoder = config.encoder.resolve(bfloat16=False)
    output.mkdir(parents=True, exist_ok=True)
    for name, source in config.data.sources.items():
        if not has_split(source, split):
            continue
        with fsspec.open(source.splits.format(split=split), "rt") as handle:
            keys = handle.read().split()
        if source.samples is not None:
            with fsspec.open(source.samples, "rb") as handle:
                samples = pandas.read_parquet(handle, columns=["media_id", "duration_s"]).set_index("media_id")
            durations = samples.loc[keys, "duration_s"].astype(float).tolist()
        else:
            dataset = WorldModelDataset(
                key_examples(name, source, keys),
                None,
                config.data,
                encoder,
                config.encoder.total_frames,
                ControlLayout(),
            )
            durations = [
                float(value)
                for value in DataLoader(ExampleDurations(dataset, len(keys)), batch_size=None, num_workers=workers)
            ]
        table = pandas.DataFrame({"key": keys, "duration": durations})
        table.to_parquet(output / f"{name}_{split}.parquet", index=False)
        readable = table.duration > 0
        print(
            f"{name} {split}: {len(table)} recordings, {int(readable.sum())} readable, "
            f"{table.duration[readable].sum() / 3600:.1f} hours",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--workers", type=int, default=28)
    args = parser.parse_args()
    main(args.config, args.output, args.split, args.workers)
