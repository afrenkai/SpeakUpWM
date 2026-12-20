from subprocess import DEVNULL, CalledProcessError, TimeoutExpired, check_output
from beartype import beartype
from jaxtyping import Float32, UInt8, jaxtyped
from safetensors.torch import save
from torch import Tensor
from SpeakUp.configs.schema import EncoderConfig
from SpeakUp.utils.example_read import ClipReader


class InvalidClip(ValueError):
    """
    not sure what I want this to say, I guess nothing for now???
    """
    pass


def clip_open_error(payload: bytes) -> str:
    """
    tries to ffprobe subprocess's check_output (based on payload byte input) and send err to /dev/null. Saves us time on torchcodec randomly exploding everywhere

    @param payload: bytes of av clip that isn't working

    Returns: str of err
    """
    try:
        probe = check_output(
            ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", "pipe:0"],
            input=payload,
            stderr=DEVNULL,
            timeout=3,
        )
    except CalledProcessError:
        return "The media file could not be read. Re-export it or download a complete copy."
    except (OSError, TimeoutExpired):
        return "The clip could not be opened for decoding. Try re-exporting it as an MP4 with audio."

    tracks = set(probe.decode().splitlines())
    missing = {"audio", "video"} - tracks
    if missing == {"audio"}:
        return "The clip has no audio track. Upload a clip with audio and video."
    if missing == {"video"}:
        return "The clip has no video track. Upload a clip with audio and video."
    if missing:
        return "The clip has no audio or video tracks. Upload a clip with both tracks."
    return "The audio or video track could not be decoded. Try re-exporting it as an MP4 with audio."


def prepare_context(payload: bytes, start: float | None, config: EncoderConfig) -> tuple[bytes, float]:
    frames, waveform, resolved_start = read_context(payload, start, config)
    context = save({"frames": frames.contiguous(), "waveform": waveform.contiguous()})
    return context, resolved_start


@jaxtyped(typechecker=beartype)
def read_context(
    payload: bytes, start: float | None, config: EncoderConfig
) -> tuple[UInt8[Tensor, "1 time 3 height width"], Float32[Tensor, "1 4 sample"], float]:
    try:
        reader = ClipReader(payload, config)
    except (RuntimeError, ValueError, IndexError, NotImplementedError) as error:
        raise InvalidClip(clip_open_error(payload)) from error

    start = max(0.0, reader.begin) if start is None else start
    context_seconds = config.context_frames / config.video_rate
    if start < reader.begin or start + context_seconds > reader.end:
        raise InvalidClip(
            f"The requested window must contain {context_seconds:g}s "
            f"of synchronized audio and video. The tracks overlap from {reader.begin:.3f}s to {reader.end:.3f}s."
        )
    try:
        frames, waveform = reader.read(start, config.context_frames, silent_steps=1)
    except (RuntimeError, ValueError, IndexError, NotImplementedError) as error:
        raise InvalidClip("Unable to decode the requested audio-video window.") from error
    return frames, waveform, start
