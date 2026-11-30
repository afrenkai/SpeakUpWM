from pathlib import Path
from omegaconf import DictConfig, OmegaConf


def load_settings(config: Path) -> DictConfig:
    """Merge parent files in list order, then apply the current file.

    Resolve each inheritance path relative to the file that declares it.
    Keep OmegaConf interpolations for the final merge.
    """
    settings = OmegaConf.load(config)
    parents = [load_settings(config.parent / parent) for parent in settings.pop("inherit", [])]
    return OmegaConf.merge(*parents, settings)


def load_run_settings(config: Path, overrides: list[str]) -> dict[str, object]:
    """Apply dotted command-line overrides before resolving interpolations."""
    merged = OmegaConf.merge(load_settings(config), OmegaConf.from_dotlist(overrides))
    return OmegaConf.to_container(merged, resolve=True)
