"""Package model weights, configuration and standalone Python loaders for the Hub."""

import argparse
import ast
import inspect
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from huggingface_hub import CommitOperationAdd, HfApi
from safetensors.torch import load_model, save
from SpeakUp.models import encoders, schema, speakup, world_model
from SpeakUp.models.schema import ModelSettings
from SpeakUp.models.speakup import SpeakUp
from SpeakUp.stage3.models.turn import TurnActor
from SpeakUp.utils import hub


def standalone_model_source() -> str:
    """
    Assemble the loader from local model definitions so an export can run outside this checkout.

    Returns:
        str - Python source for the exported Hub module.
    """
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
    """
    Write weights, config and loader code.

    @param: model - Trained model to package. (SpeakUp)
    @param: folder - Destination for model files and loader code. (Path)
    @param: model_card - Optional Markdown file copied into the export as README.md. (Path | None)

    Returns:
        None - The destination contains the model files and Python loader.
    """
    model.save_pretrained(folder)
    (folder / "hub.py").write_text(standalone_model_source())
    config = hub.SpeakUpConfig.from_pretrained(folder)
    config.auto_map = {"AutoConfig": "hub.SpeakUpConfig", "AutoModel": "hub.SpeakUpModel"}
    config.save_pretrained(folder)
    if model_card is not None:
        (folder / "README.md").write_bytes(model_card.read_bytes())


def upload_stage1(
    source: str,
    folder: Path,
    repository: str,
    dry_run: bool,
    training_checkpoint: bool = False,
    model_card: Path | None = None,
) -> None:
    """
    Export locally and upload unless this is a dry run.

    @param: source - Model location or training checkpoint directory. (str)
    @param: folder - Local export directory. (Path)
    @param: repository - Destination Hub repository. (str)
    @param: dry_run - Write the local export without uploading it. (bool)
    @param: training_checkpoint - Read a trainer checkpoint instead of a pretrained export. (bool)
    @param: model_card - Optional Markdown model card. (Path | None)

    Returns:
        None - The local export remains available even on a dry run.

    Raises:
        ValueError: If the training checkpoint contains incompatible weights.
    """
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


def upload_stage2(arguments: list[str]) -> None:
    """
    Export a self-contained stage-two model, merging any adapter into its base weights.

    @param: arguments - Command-line arguments selecting the fine-tuned model and destination. (list[str])

    Returns:
        None - The command writes or uploads the requested model export.
    """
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


def upload_stage3(arguments: list[str]) -> None:
    """
    Export the camera actor after checking its controls against the forecast model.

    Replace local training paths in the saved settings so the uploaded configuration does not depend on
    the machine that trained the actor.

    @param: arguments - Command-line arguments selecting the policy run and destination. (list[str])

    Returns:
        None - The command writes or uploads the requested policy export.

    Raises:
        ValueError: If the actor and forecast model use different control layouts.
    """
    parser = argparse.ArgumentParser(description="Publish the turn actor policy.")
    parser.add_argument("repo_id")
    parser.add_argument("run", type=Path, help="Directory containing fit/ and policy/")
    parser.add_argument("--output", type=Path, help="Save the policy locally before upload.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(arguments)
    fit = args.run / "fit"
    model = ModelSettings.model_validate_json((fit / "config.json").read_text())
    actor, run = TurnActor.from_checkpoint(args.run / "policy/actor.safetensors", model.encoder)
    if run.fit.recorded_controls != model.model.recorded_controls:
        raise ValueError("The policy and world model have different control layouts.")
    data = run.data.model_copy(update={"panorama_media": None, "synthetic_sounds": None, "source_catalogs": {}})
    settings = run.model_copy(
        update={
            "data": data,
            "fit": run.fit.model_copy(update={"checkpoint": Path("base"), "output": Path("fit")}),
            "policy": run.policy.model_copy(update={"output": Path("policy")}),
        }
    )
    files = {
        "config.json": settings.model_dump_json(indent=2).encode(),
        "model.safetensors": save(actor.state_dict()),
    }
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            (args.output / name).write_bytes(content)
    if args.dry_run:
        print({name: len(content) for name, content in files.items()})
        return
    api = HfApi()
    if api.repo_exists(args.repo_id):
        conflicts = files.keys() & set(api.list_repo_files(args.repo_id))
        if conflicts:
            parser.error(f"Refusing to overwrite existing files in {args.repo_id}: {sorted(conflicts)}")
    else:
        api.create_repo(args.repo_id, private=True)
    commit = api.create_commit(
        repo_id=args.repo_id,
        operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=content) for name, content in files.items()],
        commit_message="Add Stage 3 turn actor policy",
    )
    print(commit.oid)


if __name__ == "__main__":
    if sys.argv[1:2] == ["stage3"]:
        upload_stage3(sys.argv[2:])
        sys.exit()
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
