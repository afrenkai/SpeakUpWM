import argparse
import ast
import inspect
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from huggingface_hub import HfApi
from safetensors.torch import load_model
from SpeakUp.models import encoders, schema, speakup, world_model
from SpeakUp.models.schema import ModelSettings
from SpeakUp.models.speakup import SpeakUp
from SpeakUp.utils import hub


def standalone_model_source() -> str:
    sources = []
    for module in (schema, encoders, world_model, speakup, hub):
        source = inspect.getsource(module)
        lines = source.splitlines(keepends=True)
        for statement in reversed(ast.parse(source).body):
            if isinstance(statement, ast.ImportFrom) and statement.module.startswith("SpeakUp."):
                del lines[statement.lineno - 1 : statement.end_lineno]
        sources.append("".join(lines))
    return "\n\n".join(sources)


def export(model: SpeakUp, folder: Path, model_card: Path | None = None) -> None:
    model.save_pretrained(folder)
    (folder / "hub.py").write_text(standalone_model_source())
    config = hub.SpeakUpConfig.from_pretrained(folder)
    config.auto_map = {"AutoConfig": "hub.SpeakUpConfig", "AutoModel": "hub.SpeakUpModel"}
    config.save_pretrained(folder)
    if model_card is not None:
        (folder / "README.md").write_bytes(model_card.read_bytes())


def upload_stage2(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Upload a Stage 2 fit using hf upload.")
    parser.add_argument("repo_id")
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Override the Stage 1 directory recorded in finetune.json.",
    )
    settings, upload_options = parser.parse_known_args(arguments)
    model = SpeakUp.from_stage2_checkpoint(settings.directory, settings.checkpoint)
    with TemporaryDirectory() as folder:
        export(model, Path(folder))
        subprocess.run(["hf", "upload", settings.repo_id, folder, *upload_options], check=True)


def upload_stage1(
    source: str,
    folder: Path,
    repository: str,
    dry_run: bool,
    training_checkpoint: bool = False,
    model_card: Path | None = None,
) -> None:
    if training_checkpoint:
        checkpoint = Path(source)
        model = SpeakUp.from_config(ModelSettings.from_checkpoint(checkpoint))
        missing, unexpected = load_model(model, checkpoint / "model.safetensors", strict=False)
        if unexpected or any(not name.startswith("encoder.") for name in missing):
            raise ValueError(f"Invalid training checkpoint. Missing {missing}, unexpected {unexpected}.")
    else:
        model = SpeakUp.from_pretrained(source, strict=True)
    export(model, folder, model_card)
    if dry_run:
        print(f"Saved {folder}")
        return
    api = HfApi()
    api.create_repo(repository, private=True, exist_ok=True)
    files = ["config.json", "README.md", "model.safetensors", "hub.py"]
    print(api.upload_folder(repo_id=repository, folder_path=folder, allow_patterns=files).commit_url)


if __name__ == "__main__":
    if sys.argv[1:2] == ["stage2"]:
        upload_stage2(sys.argv[2:])
        sys.exit()
    parser = argparse.ArgumentParser(description="Export Stage 1, or use stage2 REPO_ID DIRECTORY [hf upload options].")
    parser.add_argument("source")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--repository", default="afrenkai/speakup")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--training-checkpoint", action="store_true")
    parser.add_argument("--model-card", type=Path, help="Include this Markdown file as the Hub README.")
    args = parser.parse_args()
    upload_stage1(args.source, args.folder, args.repository, args.dry_run, args.training_checkpoint, args.model_card)
