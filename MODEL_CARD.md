---
license: cc-by-4.0
tags:
- audio-visual
- model_hub_mixin
- pytorch_model_hub_mixin
- world-model
---

# SpeakUp

SpeakUp predicts future video and audio latents from a synchronized context.
Each draw starts from a different noise sample. The published checkpoint uses
36 context steps and predicts 28 future steps at 10 steps per second.
The outputs are latent tensors for both modalities.

## Generate futures from a sample video

Run these commands from the [SpeakUp source repository](https://github.com/afrenkai/CVProject).
Install `uv` and the FFmpeg libraries for TorchCodec first.

```bash
uv sync --extra cpu
curl -fL https://media.w3.org/2010/05/sintel/trailer.mp4 -o sintel-trailer.mp4
```

If the Hub asks for authentication, run `uv run --extra cpu hf auth login`.

The example uses the stereo audio and video from the *Sintel* trailer.
It starts 10 seconds into the clip. The model uses the first 3.6 seconds of
that window as context and generates the next 2.8 seconds in latent space.

Save the example as `predict_sintel.py` in the repository root.
Run it with `uv run --extra cpu predict_sintel.py`.

```python
from pathlib import Path

import torch
from transformers import AutoModel
from utils.example_read import read_clip

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AutoModel.from_pretrained("afrenkai/speakup", trust_remote_code=True).to(device).eval()

config = model.encoder_config
frames, waveform = read_clip(Path("sintel-trailer.mp4"), start=10.0, config=config)
video, audio = model.encode(frames.to(device), waveform.to(device))
context_steps = config.context_frames

future_video, future_audio = model.generate(
    video[:, :context_steps],
    audio[:, :context_steps],
    futures=2,
    steps=8,
    seed=0,
)

print(future_video.shape)  # (1, 2, 28, 256, 768)
print(future_audio.shape)  # (1, 2, 28, 2304)
```

`encode` returns normalized latents. Pass only the context time steps to
`generate`. The video result has axes `(batch, future, time, patch, feature)`.
The audio result has axes `(batch, future, time, channel * feature)`, with
left, right, and spatial features in that order. `steps` controls the number of
Euler updates. Change `seed` to draw a new set of futures for the same context.

## Compare with the recorded future

Run the prediction example on the same file. It compares one generated future
with the recorded future and reports the error of repeating the last context step.

```bash
uv run --extra cpu -m examples.predict sintel-trailer.mp4 --start 10 --steps 8
```

Sample video © Blender Foundation. [Sintel trailer attribution and license](https://commons.wikimedia.org/wiki/File:Sintel_trailer-1080p.ogv).
