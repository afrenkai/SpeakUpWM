import argparse
from functools import cached_property
from pathlib import Path
import numpy as np
import torch
from einops import rearrange
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.nn import functional
from torchvision.transforms.functional import normalize, resize
from configs.loading import load_run_settings
from models.encoders import JointEncoder, encode_cues, read_encoders
from stage2.configs.policy import NavigationBackbone, NavigationPolicyConfig


class PolicyEncoders:
    def __init__(
        self, checkpoint: Path, vjepa_source: Path, vjepa_weights: Path, device: torch.device, audio_rate: int
    ) -> None:
        self.checkpoint = checkpoint
        self.vjepa_source = vjepa_source
        self.vjepa_weights = vjepa_weights
        self.device, self.audio_rate = device, audio_rate

    @cached_property
    def speakup(self) -> tuple[JointEncoder, nn.ModuleDict]:
        return read_encoders(self.checkpoint, self.device)

    @cached_property
    def vjepa(self) -> nn.Module:
        encoder = torch.hub.load(str(self.vjepa_source), "vjepa2_1_vit_base_384", source="local", pretrained=False)[0]
        checkpoint = torch.load(self.vjepa_weights, map_location="cpu", weights_only=True)
        encoder.load_state_dict(
            {
                name.removeprefix("module.").removeprefix("backbone."): value
                for name, value in checkpoint["ema_encoder"].items()
            }
        )
        return encoder.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def vision(self, images: Tensor, encoder: NavigationBackbone) -> Tensor:
        frames = rearrange(images.to(self.device), "batch height width channel -> batch channel height width")
        autocast = torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")
        if encoder == "vjepa21_b":
            vjepa = self.vjepa
            with autocast:
                images = functional.interpolate(frames.float() / 255, (384, 384), mode="bilinear", antialias=True)
                images = normalize(images, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
                patches = vjepa(images[:, :, None].expand(-1, -1, 2, -1, -1))
        else:
            speakup, normalizers = self.speakup
            size = speakup.config.image_size
            with autocast:
                video = resize(frames, [size, size], antialias=True)[:, None]
                patches = normalizers.video(speakup.encode_video(video).float())[:, 0]
        return patches.float().mean(dim=1)

    @torch.inference_mode()
    def sound(self, waveform: Tensor) -> Tensor:
        speakup, normalizers = self.speakup
        cues = rearrange(waveform.to(self.device).float(), "batch time ear -> batch ear time")
        return encode_cues(cues, speakup, normalizers, sample_rate=self.audio_rate).flatten(1)


def cache_features(
    raw: Path,
    output: Path,
    checkpoint: Path,
    source: Path,
    weights: Path,
    settings: NavigationPolicyConfig,
) -> None:
    encoder = PolicyEncoders(checkpoint, source, weights, torch.device("cuda"), settings.sample_rate)
    for split in ("train", "validation"):
        paths = sorted((raw / split).glob("*.npz"))
        if not paths:
            raise FileNotFoundError(f"No rendered {split} scenes in {raw}.")
        for path in paths:
            destination = output / split / f"{path.stem}.safetensors"
            if destination.exists():
                continue
            with np.load(path) as payload:
                if int(payload["audio_rate"]) != settings.sample_rate:
                    raise ValueError(f"Unexpected sample rate in {path.name}.")
                frames = torch.from_numpy(payload["rgb"])
                goals = torch.from_numpy(payload["goals"])
                waveform = torch.from_numpy(payload["audio"])
                batch = settings.encoding_batch
                values = {
                    "sound": torch.cat([encoder.sound(block).half().cpu() for block in waveform.split(batch)]),
                    "targets": torch.from_numpy(payload["targets"]),
                    "lengths": torch.from_numpy(payload["lengths"]),
                    "skipped": torch.from_numpy(payload["skipped"]),
                }
            for backbone in ("speakup", "vjepa21_b"):
                for role, frameset in (("vision", frames), ("goal", goals)):
                    values[f"{backbone}_{role}"] = torch.cat(
                        [encoder.vision(block, backbone).half().cpu() for block in frameset.split(batch)]
                    )
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".partial")
            save_file(values, temporary)
            temporary.replace(destination)
            print(f"Encoded {split}/{path.stem}: {len(frames)} observations.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cache frozen visual and audio features for navigation policy training."
    )
    for name in ("raw", "output", "checkpoint", "vjepa_source", "vjepa_weights", "config"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cache_features(
        args.raw,
        args.output,
        args.checkpoint,
        args.vjepa_source,
        args.vjepa_weights,
        NavigationPolicyConfig.model_validate(load_run_settings(args.config, [])),
    )
