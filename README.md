# SpeakUp

SpeakUp is an audio-visual world model. It samples possible future video and audio
latents from a synchronized clip. The model uses a learned null action during pretraining
and generation.

## Predict from a video

Set up the repo with [uv](https://docs.astral.sh/uv/) and install the FFmpeg libraries
that TorchCodec needs. Select the extra for your hardware from `pyproject.toml`.
The commands below use the CPU extra.

```bash
uv sync --extra cpu
curl -fL https://media.w3.org/2010/05/sintel/trailer.mp4 -o sintel-trailer.mp4
uv run --extra cpu -m examples.predict sintel-trailer.mp4 --start 10 --steps 8 --futures 2 --output sintel-latents.safetensors
```

If the Hub asks for authentication, run `uv run --extra cpu hf auth login`.
The example draws two futures from the same context. It reports their mean absolute
latent error and the error of repeating the last context step.
The [model card](MODEL_CARD.md) shows how to call `encode` and `generate` directly.

The output file holds normalized `context_*`, `recorded_*`, and `predicted_*`
tensors for video and audio. Only the predicted tensors have a sample axis,
immediately after the batch axis. Read the file with `safetensors.torch.load_file`.

Sample video © Blender Foundation. [Sintel trailer attribution](https://commons.wikimedia.org/wiki/File:Sintel_trailer-1080p.ogv).

## Latents and flow matching

- The video encoder averages patch features across selected layers of frozen DINOv3.
  The default grid has 16 by 16 patches per frame at 10 frames per second.
- Dasheng encodes the left and right audio channels at its native sample rate.
  The spatial channel uses the original waveform to retain level and delay cues.
  First-order ambisonic recordings also supply directional intensity and diffuseness.
- SpeakUp normalizes each feature with saved statistics. It then averages the audio
  phases within each video step, which leaves one token per audio channel.

The model predicts the change from the last context frame for each future video step.
It predicts the future audio latents directly. Training draws a noise state and
interpolates along a straight line toward the target. The clean estimate gives the
flow velocity after division by the time remaining. The model bounds this
denominator near the clean end of the path.

When the shift exceeds one, training samples times closer to pure noise.
Training can also add noise to the context. The predictor receives the context
noise level with the flow time. The audio loss scores the left and right channels.

The predictor packs video patches and audio channel tokens at each time step.
Target tokens attend to the same or earlier target steps and all context steps.
A wider diffusion head uses the backbone features to estimate the clean targets.
During sampling, Euler updates move both modalities from noise toward a clean sample.
The sampler adds the last context frame to each predicted video change.

## Pretrain

Use `configs/pretrain/stage1.yaml` as a starting point. Its dataset mix inherits
site-specific paths from `configs/data/turing.yaml`. Set the source locations,
`SPEAKUP_ROOT`, `SPEAKUP_RUNS`, and `trainer.normalizer_from` for your setup.
The normalizer path must point to saved feature statistics.

Build the training duration tables before training. Replace the extra with the one
for your training hardware.

```bash
uv run --extra cpu -m data.durations configs/pretrain/stage1.yaml "$SPEAKUP_ROOT/durations"
uv run --extra hopper -m training.pretrain configs/pretrain/stage1.yaml
```

Training decodes segments, encodes the frames and audio, and selects complete windows.
With validation enabled, the trainer decodes clips from each available validation split.
See `slurm/pretrain.sh` for the multi-GPU training command.

## Evaluate

Run the latent evaluation on directories that contain numbered safetensors shards.
The command accepts a Hub model repository or a local Transformers export via `--model`.

```bash
uv run --extra cpu -m evals.evaluate path/to/latent-cache --output scores.json
```

The evaluation reports flow loss and continuous ranked probability score (CRPS).
It also reports CRPS divided by the mean absolute error of repeating the last context
step. A ratio below one favors the generated futures.
