from argparse import ArgumentParser
from pathlib import Path
from subprocess import check_output
import torch
from PIL import Image
from safetensors.torch import save
from torch import Tensor
from torch.nn.functional import pad
from torchcodec.decoders import VideoDecoder
from torchcodec.transforms import Resize
from Demo.backend.schema import AmbulanceSample, CameraSettings, ReplayAssets
from SpeakUp.configs.schema import EncoderConfig
from SpeakUp.stage2.models.spatial import perspective, rotate_foa


def ambulance_camera(movie: Path, sample: AmbulanceSample) -> VideoDecoder:
    return VideoDecoder(movie, seek_mode="exact", transforms=[Resize(sample.panorama_size)])


def ambulance_ears(movie: Path, sample: AmbulanceSample, camera_settings: CameraSettings) -> Tensor:
    samples = check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            movie,
            "-map",
            "0:a:0",
            "-t",
            str(sample.cutoff),
            "-ar",
            str(camera_settings.sample_rate),
            "-af",
            "pan=4.0|c0=c0|c1=c2|c2=c3|c3=c1",
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    sound = torch.frombuffer(bytearray(samples), dtype=torch.float32).reshape(-1, 4).T
    if sound.shape != (4, camera_settings.sample_rate):
        raise ValueError("Ambulance replay requires the first second of four-channel Ambisonic audio.")
    return rotate_foa(sound[None], torch.tensor([sample.heading]))[:, :2].contiguous()


def prepare_ambulance_forecast(movie: Path, config: EncoderConfig, include_policy: bool = False) -> bytes:
    sample = AmbulanceSample()
    camera_settings = CameraSettings(sample_rate=config.sample_rate)
    count = min(round(sample.cutoff * config.video_rate), config.context_frames)
    times = [sample.cutoff - index / config.video_rate for index in reversed(range(count))]
    panoramas = ambulance_camera(movie, sample).get_frames_played_at(seconds=times).data
    headings = torch.full((count,), sample.heading)

    def opening(size: int) -> Tensor:
        frames = (
            perspective(panoramas, headings, size, camera_settings.field_of_view_degrees)
            .round()
            .clamp(0, 255)
            .to(torch.uint8)
        )
        lead = frames[:1].expand(config.context_frames - count, -1, -1, -1)
        return torch.cat((lead, frames))[None]

    step = config.samples_per_frame
    samples = config.context_frames * step
    ears = ambulance_ears(movie, sample, camera_settings)[..., -samples:]
    ears = pad(ears, (samples - ears.shape[-1], step))
    waveform = torch.cat((ears, torch.zeros_like(ears)), dim=1)
    context = {"frames": opening(config.image_size), "waveform": waveform.contiguous()}
    if include_policy and config.image_size != camera_settings.image_size:
        context["policy_frames"] = opening(camera_settings.image_size)
    return save(context)


def save_view(view: Tensor, path: Path) -> None:
    pixels = view.round().clamp(0, 255).to(torch.uint8).movedim(0, -1).contiguous()
    Image.fromarray(pixels.numpy()).save(path, lossless=True)


def prepare_ambulance(movie: Path, assets: ReplayAssets) -> None:
    sample, camera_settings = AmbulanceSample(), CameraSettings()
    angles = torch.tensor(camera_settings.action_degrees)
    heading = torch.tensor([sample.heading])
    camera = ambulance_camera(movie, sample)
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
    parser = ArgumentParser(description="Prepare the recorded ambulance replay frames.")
    parser.add_argument("clip", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    prepare_ambulance(options.clip, ReplayAssets(directory=options.output))


if __name__ == "__main__":
    main()
