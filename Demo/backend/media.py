from argparse import ArgumentParser
from pathlib import Path
from subprocess import DEVNULL, CalledProcessError, TimeoutExpired, check_output
import torch
from beartype import beartype
from jaxtyping import Float32, UInt8, jaxtyped
from PIL import Image
from safetensors.torch import save
from torch import Tensor
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchcodec.transforms import Resize
from Demo.backend.schema import CameraSettings, PanoramaSample, ReplayAssets
from SpeakUp.models.schema import EncoderConfig
from SpeakUp.stage2.models.spatial import perspective, rotate_foa
from SpeakUp.utils.example_read import ClipReader


class InvalidClip(ValueError):
    """The requested window could not be read from both audio and video tracks."""


def clip_open_error(payload: bytes) -> str:
    """Use ffprobe to explain why the clip failed to open."""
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
    """
    Pack the frames and audio into safetensors.

    @param: payload - Uploaded media bytes. (bytes)
    @param: start - Offset in seconds, or None for the first usable window. (float | None)
    @param: config - Observation length, resolution and sampling rates. (EncoderConfig)

    Returns:
        tuple[bytes, float] - Safetensors bytes and actual start time in seconds.

    Raises:
        InvalidClip: If the requested observation cannot be decoded.
    """
    frames, waveform, resolved_start = read_context(payload, start, config)
    context = save({"frames": frames.contiguous(), "waveform": waveform.contiguous()})
    return context, resolved_start


@jaxtyped(typechecker=beartype)
def read_context(
    payload: bytes, start: float | None, config: EncoderConfig
) -> tuple[UInt8[Tensor, "1 time 3 height width"], Float32[Tensor, "1 4 sample"], float]:
    """
    Read synchronized frames and audio, padding the end of the waveform with silence.

    @param: payload - Uploaded media bytes. (bytes)
    @param: start - Offset in seconds, or None to use the first shared timestamp. (float | None)
    @param: config - Observation length and sampling rates. (EncoderConfig)

    Returns:
        tuple[Tensor, Tensor, float] - RGB frames, padded waveform and resolved start time in seconds.

    Raises:
        InvalidClip: If the clip cannot be opened or decoded, or the window falls outside the shared track duration.
    """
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


def panorama_camera(movie: Path, sample: PanoramaSample) -> VideoDecoder:
    """Open the panorama with exact seeking."""
    return VideoDecoder(movie, seek_mode="exact", transforms=[Resize(sample.panorama_size)])


def prepare_panorama_context(
    movie: Path, config: EncoderConfig, sample: PanoramaSample, *, include_policy: bool = False
) -> bytes:
    """
    Render a fixed camera view and rotate the audio to match.

    Pad short clips with the first frame and silence.

    @param: movie - Panoramic recording with four-channel audio. (Path)
    @param: config - Forecast model's observation settings. (EncoderConfig)
    @param: sample - Camera heading, cutoff time and audio channel order. (PanoramaSample)
    @param: include_policy - Whether to include a separate crop for the actor. (bool)

    Returns:
        bytes - Serialized frames and camera-relative audio.

    Raises:
        InvalidClip: If the audio does not contain four complete channels through the cutoff.
    """
    camera = CameraSettings()
    count = min(round(sample.cutoff * config.video_rate), config.context_frames)
    times = [sample.cutoff - index / config.video_rate for index in reversed(range(count))]
    panoramas = panorama_camera(movie, sample).get_frames_played_at(seconds=times).data
    headings = torch.full((count,), sample.heading)

    def opening(size: int) -> UInt8[Tensor, "1 time 3 height width"]:
        """Pad short clips with copies of the first frame."""
        frames = (
            perspective(panoramas, headings, size, camera.field_of_view_degrees).round().clamp(0, 255).to(torch.uint8)
        )
        lead = frames[:1].expand(config.context_frames - count, -1, -1, -1)
        return torch.cat((lead, frames))[None]

    decoder = AudioDecoder(movie, sample_rate=config.sample_rate)
    audio = decoder.get_samples_played_in_range(start_seconds=0, stop_seconds=sample.cutoff).data
    if audio.shape != (4, round(sample.cutoff * config.sample_rate)):
        raise InvalidClip("Expected four channels of panoramic audio through the cutoff.")
    samples = config.context_frames * config.samples_per_frame
    ordered = audio[list(sample.channel_order), -samples:]
    stereo = rotate_foa(ordered[None], headings[:1])[:, :2]
    waveform = stereo.new_zeros((1, 4, samples + config.samples_per_frame))
    waveform[:, :2, samples - stereo.shape[-1] : samples] = stereo
    context = {"frames": opening(config.image_size), "waveform": waveform}
    if include_policy and config.image_size != camera.image_size:
        context["policy_frames"] = opening(camera.image_size)
    return save(context)


def save_view(view: Float32[Tensor, "3 height width"], path: Path) -> None:
    """Save a lossless RGB still."""
    pixels = view.round().clamp(0, 255).to(torch.uint8).movedim(0, -1).contiguous()
    Image.fromarray(pixels.numpy()).save(path, lossless=True)


def prepare_panorama_replay(movie: Path, assets: ReplayAssets) -> None:
    """Save the opening and the recorded left, straight and right views for replay."""
    sample, camera_settings = PanoramaSample(), CameraSettings()
    angles = torch.tensor(camera_settings.action_degrees)
    heading = torch.tensor([sample.heading])
    camera = panorama_camera(movie, sample)
    panoramas = camera.get_frames_played_at(
        seconds=[sample.cutoff, sample.cutoff + camera_settings.forecast_seconds]
    ).data
    opening = perspective(panoramas[:1], heading, camera_settings.image_size, camera_settings.field_of_view_degrees)
    replays = perspective(
        panoramas[1:].expand(len(angles), -1, -1, -1),
        heading + angles,
        camera_settings.image_size,
        camera_settings.field_of_view_degrees,
    )
    assets.directory.mkdir(parents=True, exist_ok=True)
    footage = assets.footage()
    save_view(opening[0], footage["opening"])
    for index, name in enumerate(("left", "center", "right")):
        save_view(replays[index], footage[name])


def main() -> None:
    """Generate the replay stills."""
    parser = ArgumentParser(description="Prepare the recorded ambulance replay frames.")
    parser.add_argument("clip", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    prepare_panorama_replay(options.clip, ReplayAssets(directory=options.output))


if __name__ == "__main__":
    main()
