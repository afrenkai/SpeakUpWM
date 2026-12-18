from pathlib import Path
from urllib.parse import urlsplit
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.constants import HF_HUB_OFFLINE
from Demo.backend.schema import AmbulanceSample, HubEncoderConfig
from SpeakUp.configs.schema import EncoderConfig


def read_encoder_config(config_path: Path) -> EncoderConfig:
    return HubEncoderConfig.model_validate_json(config_path.read_text()).encoder


def load_encoder_config(model_path: str, revision: str | None) -> EncoderConfig:
    return read_encoder_config(Path(hf_hub_download(model_path, "config.json", revision=revision)))


def forecast_snapshot(model_path: str, revision: str | None) -> Path:
    return Path(snapshot_download(model_path, revision=revision, allow_patterns=["config.json", "model.safetensors"]))


def turn_snapshot() -> Path:
    return Path(
        snapshot_download(
            AmbulanceSample().bundle_repo,
            allow_patterns=[
                "turn_config.json",
                "stereo.safetensors",
                "mono.safetensors",
                "muted.safetensors",
                "yaw-forecast.safetensors",
            ],
        )
    )


def vjepa_checkpoint() -> Path:
    url = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt"
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlsplit(url).path).name
    if checkpoint.is_file():
        return checkpoint
    if HF_HUB_OFFLINE:
        raise FileNotFoundError(f"Missing V-JEPA checkpoint at {checkpoint}. Run warm_cache before serving offline.")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.hub.download_url_to_file(url, str(checkpoint))
    return checkpoint
