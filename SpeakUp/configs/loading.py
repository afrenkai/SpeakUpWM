from pathlib import Path
from omegaconf import DictConfig, OmegaConf


def load_settings(config: Path) -> DictConfig:
    """
    Merge parent configurations from left to right, then apply the child's values

    @param: config - YAML file whose inheritance chain to load. (Path)

    Returns:
        DictConfig - Merged settings with interpolations still unresolved.
    """
    settings = OmegaConf.load(config)
    parents = [load_settings(config.parent / parent) for parent in settings.pop("inherit", [])]
    return OmegaConf.merge(*parents, settings)


def load_run_settings(config: Path, overrides: list[str]) -> dict[str, object]:
    """
    Apply CLI overrides before resolving references

    @param: config - Root YAML configuration. (Path)
    @param: overrides - Command-line assignments applied in order. (list[str])

    Returns:
        dict[str, object] - Resolved settings as ordinary Python values.
    """
    merged = OmegaConf.merge(load_settings(config), OmegaConf.from_dotlist(overrides))
    return OmegaConf.to_container(merged, resolve=True)
