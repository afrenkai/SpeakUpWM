import argparse
from pathlib import Path
import fsspec
import pandas
from torch.utils.data import DataLoader
from configs.loading import load_run_settings
from configs.schema import PretrainConfig
from data.clips import ClipDataset, key_examples


def main(config_path: Path, output: Path, split: str, workers: int) -> None:
    """Write one recording duration table per source with the requested split.

    Use indexed durations for sharded media. For other media, measure the
    shared audio and video time range and record -1 for unreadable streams.
    """
    config = PretrainConfig.model_validate(load_run_settings(config_path, []))
    output.mkdir(parents=True, exist_ok=True)
    for name, source in config.data.sources.items():
        filesystem, path = fsspec.core.url_to_fs(source.splits.format(split=split))
        if not filesystem.exists(path):
            continue
        keys = filesystem.cat_file(path).decode().split()
        if source.samples is not None:
            with fsspec.open(source.samples, "rb") as handle:
                samples = pandas.read_parquet(handle, columns=["media_id", "duration_s"]).set_index("media_id")
            durations = samples.loc[keys, "duration_s"].astype(float).tolist()
        else:
            dataset = ClipDataset(key_examples(name, source, keys), config.data, config.encoder)
            loader = DataLoader(dataset.examples, batch_size=None, num_workers=workers, collate_fn=dataset.duration)
            durations = [float(value) for value in loader]
        table = pandas.DataFrame({"key": keys, "duration": durations})
        table.to_parquet(output / f"{name}_{split}.parquet", index=False)
        readable = table.duration > 0
        hours = table.duration[readable].sum() / 3600
        print(f"{name} {split}: {len(table)} recordings, {int(readable.sum())} readable, {hours:.1f} hours", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--workers", type=int, default=28)
    args = parser.parse_args()
    main(args.config, args.output, args.split, args.workers)
