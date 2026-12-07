from argparse import ArgumentParser
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import torch
from PIL import Image
from safetensors.torch import save
from torch import Tensor
from torch.nn.functional import pad
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchcodec.transforms import Resize
from backend.schema import AmbulanceSample, ReplayAssets, TurnBundle
from configs.schema import EncoderConfig
from stage2.data.panoramic_turn import perspective, rotate_foa


def ambulance_camera(movie: Path, sample: AmbulanceSample) -> VideoDecoder:
    return VideoDecoder(
        movie, seek_mode="exact", transforms=[Resize(sample.panorama_size)]
    )


def ambulance_ears(movie: Path, sample: AmbulanceSample, bundle: TurnBundle) -> Tensor:
    with TemporaryDirectory(prefix="speakup-ambulance-") as directory:
        reordered = Path(directory) / "ambisonic-wyzx.wav"
        run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(movie),
                "-map",
                "0:a:0",
                "-af",
                "pan=4.0|c0=c0|c1=c2|c2=c3|c3=c1",
                "-c:a",
                "pcm_f32le",
                str(reordered),
            ],
            check=True,
        )
        audio = AudioDecoder(reordered, sample_rate=bundle.sample_rate)
        sound = audio.get_samples_played_in_range(
            start_seconds=0.0, stop_seconds=sample.cutoff
        ).data
    if sound.shape != (4, bundle.sample_rate):
        raise ValueError(
            "Ambulance replay requires the first second of four-channel Ambisonic audio."
        )
    return rotate_foa(sound[None], torch.tensor([sample.heading]))[:, :2].contiguous()


def prepare_ambulance_observation(movie: Path) -> bytes:
    sample, bundle = AmbulanceSample(), TurnBundle()
    panorama = (
        ambulance_camera(movie, sample)
        .get_frames_played_at(seconds=[sample.cutoff])
        .data
    )
    frame = perspective(
        panorama,
        torch.tensor([sample.heading]),
        bundle.image_size,
        bundle.field_of_view_degrees,
    )
    return save(
        {"frame": frame.contiguous(), "ears": ambulance_ears(movie, sample, bundle)}
    )


def prepare_ambulance_forecast(movie: Path, config: EncoderConfig) -> bytes:
    sample = AmbulanceSample()
    bundle = TurnBundle(sample_rate=config.sample_rate)
    count = min(round(sample.cutoff * config.video_rate), config.context_frames)
    times = [
        sample.cutoff - index / config.video_rate for index in reversed(range(count))
    ]
    panoramas = ambulance_camera(movie, sample).get_frames_played_at(seconds=times).data
    frames = (
        perspective(
            panoramas,
            torch.full((count,), sample.heading),
            config.image_size,
            bundle.field_of_view_degrees,
        )
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
    )
    # Repeat the opening frame for the missing history and pad the corresponding audio with silence.
    lead = frames[:1].expand(config.context_frames - count, -1, -1, -1)
    frames = torch.cat((lead, frames))[None]
    step = config.sample_rate // config.video_rate
    samples = config.context_frames * step
    ears = ambulance_ears(movie, sample, bundle)[..., -samples:]
    ears = pad(ears, (samples - ears.shape[-1], step))
    waveform = torch.cat((ears, torch.zeros_like(ears)), dim=1)
    return save({"frames": frames.contiguous(), "waveform": waveform.contiguous()})


def save_view(view: Tensor, path: Path) -> None:
    pixels = view.round().clamp(0, 255).to(torch.uint8).movedim(0, -1).contiguous()
    Image.fromarray(pixels.numpy()).save(path, lossless=True)


def prepare_ambulance(movie: Path, assets: ReplayAssets) -> None:
    sample, bundle = AmbulanceSample(), TurnBundle()
    angles = torch.tensor(bundle.action_degrees)
    heading = torch.tensor([sample.heading])
    camera = ambulance_camera(movie, sample)
    panoramas = camera.get_frames_played_at(
        seconds=[sample.cutoff, sample.cutoff + bundle.forecast_seconds]
    ).data
    opening = perspective(
        panoramas[:1], heading, bundle.image_size, bundle.field_of_view_degrees
    )
    replays = perspective(
        panoramas[1:].expand(len(angles), -1, -1, -1),
        heading + angles,
        bundle.image_size,
        bundle.field_of_view_degrees,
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
