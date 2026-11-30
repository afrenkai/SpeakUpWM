from pathlib import Path
import torch
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchcodec.transforms import Resize
from configs.schema import EncoderConfig


def read_clip(path: Path, start: float, config: EncoderConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode a full model window from a video file with an audio track.

    Start is the clip offset in seconds. Return frames and waveform with a
    batch axis. Pad stereo with two silent channels for up and front.
    """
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
