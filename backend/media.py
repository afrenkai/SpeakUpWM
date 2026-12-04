from pathlib import Path
from subprocess import DEVNULL, PIPE, CalledProcessError, TimeoutExpired, run
from beartype import beartype
from huggingface_hub import hf_hub_download
from jaxtyping import Float32, UInt8, jaxtyped
from safetensors.torch import save
from torch import Tensor
from backend.schema import HubEncoderConfig
from configs.schema import EncoderConfig
from utils.example_read import ClipReader


class InvalidClip(ValueError):
    pass


def clip_open_error(path: Path) -> str:
    try:
        probe = run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                "--",
                str(path),
            ],
            stdout=PIPE,
            stderr=DEVNULL,
            check=True,
            timeout=3,
            text=True,
        )
    except CalledProcessError:
        return "The media file could not be read. Re-export it or download a complete copy."
    except (OSError, TimeoutExpired):
        return "The clip could not be opened for decoding. Try re-exporting it as an MP4 with audio."

    tracks = set(probe.stdout.splitlines())
    missing = {"audio", "video"} - tracks
    if missing == {"audio"}:
        return "The clip has no audio track. Upload a clip with audio and video."
    if missing == {"video"}:
        return "The clip has no video track. Upload a clip with audio and video."
    if missing:
        return "The clip has no audio or video tracks. Upload a clip with both tracks."
    return "The audio or video track could not be decoded. Try re-exporting it as an MP4 with audio."


def load_encoder_config(model_path: str, revision: str | None) -> EncoderConfig:
    config_path = hf_hub_download(model_path, "config.json", revision=revision)
    return HubEncoderConfig.model_validate_json(Path(config_path).read_text()).encoder


def prepare_context(path: Path, start: float, config: EncoderConfig) -> bytes:
    frames, waveform = read_context(path, start, config)
    return save({"frames": frames.contiguous(), "waveform": waveform.contiguous()})


@jaxtyped(typechecker=beartype)
def read_context(
    path: Path, start: float, config: EncoderConfig
) -> tuple[UInt8[Tensor, "1 time 3 height width"], Float32[Tensor, "1 4 sample"]]:
    try:
        reader = ClipReader(path, config)
    except (RuntimeError, ValueError, IndexError, NotImplementedError) as error:
        raise InvalidClip(clip_open_error(path)) from error

    context_seconds = config.context_frames / config.video_rate
    if start < reader.begin or start + context_seconds > reader.end:
        raise InvalidClip(
            f"The requested window must contain {context_seconds:g}s "
            f"of synchronized audio and video. The tracks overlap from {reader.begin:.3f}s to {reader.end:.3f}s."
        )
    try:
        # The existing audio encoder uses one step past the context. Supply silence for that step.
        return reader.read(start, config.context_frames, silent_steps=1)
    except (RuntimeError, ValueError, IndexError, NotImplementedError) as error:
        raise InvalidClip(
            "Unable to decode the requested audio-video window."
        ) from error
