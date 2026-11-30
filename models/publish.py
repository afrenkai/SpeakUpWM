import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import load_file
from models.speakup import SpeakUp


def load_run(run: Path, checkpoint: Path, use_ema: bool) -> SpeakUp:
    settings = json.loads((run / "config.json").read_text())
    model = SpeakUp(settings["encoder"], settings["model"], settings["objective"])
    if use_ema:
        averaged = torch.load(checkpoint / "ema.pt", map_location="cpu", weights_only=False)
        weights = {name.removeprefix("module."): tensor for name, tensor in averaged.items() if name != "n_averaged"}
    else:
        weights = load_file(checkpoint / "model.safetensors")
    missing = model.load_state_dict(weights, strict=False).missing_keys
    assert all(name.startswith("encoder.") for name in missing), missing
    return model.eval()


def main(run: Path, checkpoint: Path, repository: str, private: bool, use_ema: bool) -> None:
    print(load_run(run, checkpoint, use_ema).push_to_hub(repository, private=private), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("repository")
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    main(args.run, args.checkpoint, args.repository, not args.public, not args.raw)
