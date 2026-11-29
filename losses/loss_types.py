from dataclasses import dataclass
from torch import Tensor
from transport.transport_types import AudioVisualInterpolant


@dataclass(frozen=True)
class FlowTerms:
    loss: Tensor
    video_loss: Tensor
    audio_loss: Tensor
    clean_video: Tensor
    interpolant: AudioVisualInterpolant
    context_video: Tensor
    context_audio: Tensor
    context_noise: Tensor | None
