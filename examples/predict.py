import argparse
from pathlib import Path
import torch
from transformers import AutoModel
from utils.example_read import read_clip 


def main(path: Path, start: float, sampling_steps: int, n_futures: int) -> None:
    """
    little sample driver main for testing prediction. will likely serve as basis for HF

    loads the model
    @param path: ugly but path to pass to the read_clip helper fn as to where to read from
    @param start: where in the clip to start from (frames-wise)
    @param sampling_steps: how many sde/ode solver steps to use in pred
    @param n_futures: how many stochastic latent futures to predict at the same time. Default 1

    Returns: 
        None (just some logs printed to stdout)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AutoModel.from_pretrained("afrenkai/speakup", trust_remote_code=True).to(device).eval()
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
