import argparse
from pathlib import Path
import torch
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchcodec.transforms import Resize
from configs.schema import EncoderConfig
from models.speakup import SpeakUp


def read_clip(path: Path, start: float, config: EncoderConfig) -> tuple[torch.Tensor, torch.Tensor]:
    frame_count = config.total_frames
    seconds = frame_count / config.video_rate

    video = VideoDecoder(str(path), transforms=[Resize((config.image_size, config.image_size))])
    frame_times = [start + (frame + 1) / config.video_rate for frame in range(frame_count)]
    frames = video.get_frames_played_at(seconds=frame_times).data

    audio = AudioDecoder(str(path), sample_rate=config.sample_rate, num_channels=2)
    stereo = audio.get_samples_played_in_range(start_seconds=start, stop_seconds=start + seconds + 0.1).data
    stereo = stereo[:, : frame_count * config.sample_rate // config.video_rate]
    silence = torch.zeros(2, stereo.shape[-1])
    waveform = torch.cat([stereo, silence])

    return frames.unsqueeze(0), waveform.unsqueeze(0)


def main(path: Path, start: float, sampling_steps: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SpeakUp.from_pretrained("afrenkai/speakup").to(device).eval()
    config = model.encoder_config

    frames, waveform = read_clip(path, start, config)
    video, audio = model.encode(frames.to(device), waveform.to(device))

    past = config.context_frames
    past_video, future_video = video[:, :past], video[:, past:]
    past_audio, future_audio = audio[:, :past], audio[:, past:]

    predicted_video, predicted_audio = model.generate(past_video, past_audio, steps=sampling_steps)
    predicted_video, predicted_audio = predicted_video[:, 0], predicted_audio[:, 0]

    last_video, last_audio = past_video[:, -1:], past_audio[:, -1:]

    print(f"seen {past / config.video_rate:.1f} s, predicted {future_video.shape[1] / config.video_rate:.1f} s")
    print(f"predicted video latents {tuple(predicted_video.shape)}")
    print(f"predicted audio latents {tuple(predicted_audio.shape)}")
    print(f"video error, model:           {(predicted_video - future_video).abs().mean():.4f}")
    print(f"video error, copy last frame: {(last_video - future_video).abs().mean():.4f}")
    print(f"audio error, model:           {(predicted_audio - future_audio).abs().mean():.4f}")
    print(f"audio error, copy last frame: {(last_audio - future_audio).abs().mean():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    main(args.video, args.start, args.steps)
