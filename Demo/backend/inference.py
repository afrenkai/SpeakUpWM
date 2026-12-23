from functools import cached_property
import torch
from beartype import beartype
from jaxtyping import Float32, UInt8, jaxtyped
from safetensors.torch import load, save
from torch import Tensor, nn
from torchao.quantization import (
    Float8DynamicActivationFloat8WeightConfig,
    PerRow,
    quantize_,
)
from Demo.backend.comparison import VJepa, forecast_artifact
from Demo.backend.policy import LivePolicy, forecast_snapshot
from Demo.backend.schema import DeploymentSettings, ForecastOptions
from SpeakUp.models.speakup import SpeakUp
from SpeakUp.utils.hub import SpeakUpConfig


def cast_fp8_inputs(module: nn.Module, inputs: tuple[Tensor]) -> tuple[Tensor]:
    """Cast to bfloat16 before the FP8 layer."""
    return (inputs[0].to(torch.bfloat16),)


class ForecastStage:
    """Run the stereo forecast, optional comparisons and camera policy on one device."""

    def __init__(self, runtime: DeploymentSettings) -> None:
        """Set up the model and optional FP8 layers."""
        self.device = torch.device("cuda:0")
        self.model_path = runtime.model_path
        snapshot = forecast_snapshot(runtime.model_path, runtime.model_revision)
        config = SpeakUpConfig.from_pretrained(snapshot)
        config.resize(runtime.image_size)
        self.model = SpeakUp.from_pretrained(snapshot, encoder=config.encoder, model=config.model, strict=True)
        self.model.to(self.device)
        predictor = self.model.predictor
        if runtime.precision == "fp8":
            for block in (*predictor.backbone_blocks, *predictor.diffusion_head["blocks"]):
                for feed_forward in (
                    block.feed_forward,
                    block.audio_layers["feed_forward"],
                ):
                    quantize_(
                        feed_forward.bfloat16(),
                        Float8DynamicActivationFloat8WeightConfig(granularity=PerRow(), set_inductor_config=False),
                    )
                    feed_forward.register_forward_pre_hook(cast_fp8_inputs)
        self.model.eval()
        self.policy = None
        self.policy_metadata: dict[str, str] = {}
        if runtime.policy_path and runtime.world_path:
            world = forecast_snapshot(runtime.world_path, runtime.world_revision)
            policy = forecast_snapshot(runtime.policy_path, runtime.policy_revision)
            self.policy = LivePolicy(policy, world, self.device)
            self.policy_metadata = {
                "world": runtime.world_path,
                "world_revision": world.name,
                "policy": runtime.policy_path,
                "policy_revision": policy.name,
                "speakup_action_source": "Turn actor policy",
            }

    @cached_property
    def baseline(self) -> VJepa:
        """Load the video-only model once, on the first comparison."""
        config = self.model.encoder_config
        return VJepa.from_hub(self.device, config.total_frames, config.context_frames)

    @jaxtyped(typechecker=beartype)
    def forecast(
        self,
        frames: UInt8[Tensor, "1 time 3 height width"],
        waveform: Float32[Tensor, "1 4 sample"],
        options: ForecastOptions,
    ) -> dict[str, Tensor]:
        """Run the requested comparisons on the GPU."""
        return forecast_artifact(
            self.model,
            frames.to(self.device),
            waveform.to(self.device),
            options,
            self.baseline if options.compare else None,
        )

    def warmup(self) -> None:
        """Run two steps on dummy inputs."""
        config = self.model.encoder_config
        frames = torch.zeros(
            (1, config.context_frames, 3, config.image_size, config.image_size),
            dtype=torch.uint8,
        )
        waveform = torch.zeros((1, 4, (config.context_frames + 1) * config.samples_per_frame))
        self.forecast(frames, waveform, ForecastOptions(steps=2))
        torch.cuda.synchronize(self.device)

    def generate(self, context: bytes, options: ForecastOptions) -> bytes:
        """
        Serialize the forecast and the settings needed to play it back.

        Panoramas may include a separate crop for the camera policy.

        @param: context - Safetensors payload from the clip decoder. (bytes)
        @param: options - Sampling parameters and resolved clip offset. (ForecastOptions)

        Returns:
            bytes - Safetensors bytes containing predictions and run metadata.
        """
        config = self.model.encoder_config
        observed = load(context)
        frames, waveform = observed["frames"], observed["waveform"]
        assert frames.shape == (
            1,
            config.context_frames,
            3,
            config.image_size,
            config.image_size,
        )
        assert waveform.shape == (1, 4, (config.context_frames + 1) * config.samples_per_frame)
        prediction = self.forecast(frames, waveform, options)
        if self.policy is not None:
            policy_frames = observed.get("policy_frames", frames)
            prediction.update(self.policy.predict(policy_frames, waveform, options.seed, options.compare))
        return save(
            {name: value.cpu().contiguous() for name, value in prediction.items()},
            metadata={
                "model": self.model_path,
                "start_seconds": str(options.start),
                "context_steps": str(config.context_frames),
                "steps_per_second": str(config.video_rate),
                "image_size": str(config.image_size),
                "seed": str(options.seed),
                "euler_steps": str(options.steps),
                **self.policy_metadata,
            },
        )
