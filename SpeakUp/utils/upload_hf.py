import argparse
import ast
import re
import shutil
from pathlib import Path
from huggingface_hub import HfApi
from safetensors.torch import save_model
from transformers import AutoModel
from SpeakUp.utils.hub import SpeakUpModel


def export(model: SpeakUpModel, folder: Path, model_card: Path | None = None) -> None:
    card = None if model_card is None else model_card.read_bytes()
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    model.config.auto_map = {
        "AutoConfig": "SpeakUp_utils_hub_types.SpeakUpConfig",
        "AutoModel": "SpeakUp_utils_hub.SpeakUpModel",
    }
    model.config.save_pretrained(folder)
    save_model(model.speakup, str(folder / "model.safetensors"))
    if card is not None:
        (folder / "README.md").write_bytes(card)
    root = Path(__file__).resolve().parents[2]
    sources: dict[str, str] = {}
    pending = [SpeakUpModel.__module__]
    while pending:
        module = pending.pop()
        if module not in sources:
            sources[module] = (root / Path(*module.split(".")).with_suffix(".py")).read_text()
            pending.extend(
                node.module
                for node in ast.walk(ast.parse(sources[module]))
                if isinstance(node, ast.ImportFrom)
                and node.module is not None
                and (root / Path(*node.module.split(".")).with_suffix(".py")).is_file()
            )
    for module, source in sources.items():
        for imported in sources:
            source = re.sub(
                rf"^from {re.escape(imported)} import",
                f"from .{imported.replace('.', '_')} import",
                source,
                flags=re.MULTILINE,
            )
        (folder / f"{module.replace('.', '_')}.py").write_text(source)


def main(
    source: str,
    folder: Path,
    repository: str,
    dry_run: bool,
    training_checkpoint: bool = False,
    model_card: Path | None = None,
) -> None:
    model = (
        SpeakUpModel.from_training_checkpoint(Path(source))
        if training_checkpoint
        else SpeakUpModel.from_pretrained(source)
    )
    export(model, folder, model_card)
    del model
    AutoModel.from_pretrained(str(folder), trust_remote_code=True)
    files = {path.name: path.stat().st_size for path in folder.iterdir()}
    print(f"saved and reloaded {folder}: {files}", flush=True)
    if dry_run:
        print(f"dry run: would push {sorted(files)} to {repository}", flush=True)
        return
    api = HfApi()
    print(f"authenticated as {api.whoami()['name']}", flush=True)
    api.create_repo(repository, private=True, exist_ok=True)
    print(f"pushed {api.upload_folder(repo_id=repository, folder_path=folder).commit_url}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--repository", default="afrenkai/speakup")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--training-checkpoint", action="store_true")
    parser.add_argument("--model-card", type=Path, help="Include this Markdown file as the Hub README.")
    args = parser.parse_args()
    main(args.source, args.folder, args.repository, args.dry_run, args.training_checkpoint, args.model_card)
