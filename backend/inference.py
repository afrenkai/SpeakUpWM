from functools import cached_property
from pathlib import Path
import torch
from beartype import beartype
from einops import rearrange
from flashinfer.prefill import single_prefill_with_kv_cache
from huggingface_hub import snapshot_download
from jaxtyping import Float32, UInt8, jaxtyped
from safetensors.torch import load_file, load_model, save_file
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from torch import Tensor, nn
from torchao.quantization import (
    Float8DynamicActivationFloat8WeightConfig,
    PerRow,
    quantize_,
)
from backend.comparison import VJepa, forecast_artifact
from backend.recorded_turn import RecordedTurn
from backend.schema import (
    ForecastJob,
    ForecastOptions,
    Precision,
    ReplayJob,
    TurnBundle,
)
from configs.schema import EncoderConfig, WorldModelConfig
from models.world_model import Attention, AttentionContext
from stage2.configs.schema import TransitionConfig
from stage2.models.transition import InspectionPolicy
from utils.hub import SpeakUpModel
from utils.hub_types import SpeakUpConfig


class FlashInferCrossAttention(nn.Module):
    def __init__(self, attention: Attention) -> None:
        super().__init__()
        self.attention = attention

    def prepare_context(self, context: Tensor) -> AttentionContext:
        return self.attention.prepare_context(context)

    def forward(self, query: Tensor, context: AttentionContext, mask: None) -> Tensor:
        attention = self.attention
        queries, keys, values = (
            rearrange(
                tokens,
                "1 time token (head feature) -> (time token) head feature",
                head=attention.heads,
            )
            for tokens in (
                attention.project(query, "query"),
                context.keys,
                context.values,
            )
        )
        attended = single_prefill_with_kv_cache(
            queries.to(values.dtype).contiguous(),
            keys.to(values.dtype).contiguous(),
            values.contiguous(),
            backend="fa3",
        )
        grid = rearrange(
            attended,
            "(time token) head feature -> 1 time token (head feature)",
            token=query.shape[2],
        )
        return attention.project(grid, "output")


def cast_fp8_inputs(module: nn.Module, inputs: tuple[Tensor]) -> tuple[Tensor]:
    return (inputs[0].to(torch.bfloat16),)


class ForecastStage:
    def __init__(
        self,
        model_path: str,
        gpu_id: int,
        image_size: int,
        precision: Precision,
        revision: str | None,
        policy_path: str | None,
    ) -> None:
        self.device = torch.device("cuda", gpu_id)
        torch.cuda.set_device(self.device)
        snapshot = snapshot_download(
            model_path,
            revision=revision,
            allow_patterns=["config.json", "model.safetensors"],
        )
        config = SpeakUpConfig.from_pretrained(snapshot)
        checkpoint_encoder = EncoderConfig.model_validate(config.encoder)
        self.checkpoint_encoder = checkpoint_encoder
        checkpoint_model = WorldModelConfig.model_validate(config.model)
        config.model = {
            **config.model,
            "attention_backend": "flex_flash",
            "spatial_grid": checkpoint_model.grid_for_image_size(
                checkpoint_encoder, image_size
            ),
        }
        config.encoder = {**config.encoder, "image_size": image_size, "bfloat16": True}
        self.policy = None
        if policy_path is None:
            self.model = SpeakUpModel.from_pretrained(snapshot, config=config)
        else:
            directory = Path(policy_path)
            settings = TransitionConfig.from_fit(directory)
            config.model["recorded_controls"] = (
                settings.fit.recorded_controls.model_dump()
            )
            self.model = SpeakUpModel(config)
            missing, unexpected = load_model(
                self.model.speakup, Path(snapshot) / "model.safetensors", strict=False
            )
            adapter = load_file(directory / "stage2.safetensors")
            if missing.difference(adapter) or unexpected:
                raise ValueError(
                    "The inspection policy requires its matching base checkpoint."
                )
            updates = self.model.speakup.load_state_dict(adapter, strict=False)
            if updates.unexpected_keys:
                raise ValueError(
                    f"Unrecognized action-adapter weights: {updates.unexpected_keys}."
                )
            self.policy = InspectionPolicy(
                directory, settings, checkpoint_encoder, self.device
            )
        self.model.to(self.device)
        self.model_path = model_path
        predictor = self.model.speakup.predictor
        for block in (*predictor.backbone_blocks, *predictor.diffusion_head["blocks"]):
            block.cross_attention = FlashInferCrossAttention(block.cross_attention)
            if precision == "fp8":
                for feed_forward in (
                    block.feed_forward,
                    block.audio_layers["feed_forward"],
                ):
                    quantize_(
                        feed_forward.bfloat16(),
                        Float8DynamicActivationFloat8WeightConfig(
                            granularity=PerRow(), set_inductor_config=False
                        ),
                    )
                    feed_forward.register_forward_pre_hook(cast_fp8_inputs)
        self.model.eval()

    @cached_property
    def recorded_turn(self) -> RecordedTurn | None:
        if self.model_path != TurnBundle().base_model:
            return None
        return RecordedTurn.from_hub(
            self.model.speakup.encoder,
            self.model.speakup.normalizer,
            self.device,
            self.checkpoint_encoder,
        )

    @cached_property
    def baseline(self) -> VJepa:
        config = self.model.encoder_config
        return VJepa.from_hub(self.device, config.total_frames, config.context_frames)

    @jaxtyped(typechecker=beartype)
    def forecast(
        self,
        frames: UInt8[Tensor, "1 time 3 height width"],
        waveform: Float32[Tensor, "1 4 sample"],
        options: ForecastOptions,
    ) -> dict[str, Tensor]:
        return forecast_artifact(
            self.model,
            frames.to(self.device),
            waveform.to(self.device),
            options,
            self.baseline if options.compare else None,
            self.policy,
        )

    def warmup(self) -> None:
        config = self.model.encoder_config
        frames = torch.zeros(
            (1, config.context_frames, 3, config.image_size, config.image_size),
            dtype=torch.uint8,
        )
        waveform = torch.zeros(
            (
                1,
                4,
                (config.context_frames + 1) * (config.sample_rate // config.video_rate),
            )
        )
        self.forecast(frames, waveform, ForecastOptions(steps=2))
        torch.cuda.synchronize(self.device)

    def run(self, payload: StagePayload) -> dict[str, str]:
        request = payload.request.inputs
        if isinstance(request, dict) and request.get("kind") == "ambulance":
            recorded = self.recorded_turn
            if recorded is None:
                raise ValueError(
                    "The ambulance replay requires the published SpeakUp checkpoint."
                )
            replay = ReplayJob.model_validate(request)
            observed = load_file(replay.context_path)
            recorded.save(observed["frame"], observed["ears"], replay.output_path)
            return {}
        job = ForecastJob.model_validate(request)
        config = self.model.encoder_config
        context = load_file(job.context_path)
        frames, waveform = context["frames"], context["waveform"]
        assert frames.shape == (
            1,
            config.context_frames,
            3,
            config.image_size,
            config.image_size,
        )
        assert waveform.shape == (
            1,
            4,
            (config.context_frames + 1) * (config.sample_rate // config.video_rate),
        )
        prediction = self.forecast(frames, waveform, job.options)
        save_file(
            {name: value.cpu().contiguous() for name, value in prediction.items()},
            job.output_path,
            metadata={
                "model": self.model_path,
                "start_seconds": str(job.options.start),
                "context_steps": str(config.context_frames),
                "steps_per_second": str(config.video_rate),
                "image_size": str(config.image_size),
                "seed": str(job.options.seed),
                "euler_steps": str(job.options.steps),
                "speakup_action_source": (
                    "Inspection policy" if self.policy is not None else "Visual match"
                ),
            },
        )
        return {}


def create_forecast_stage(
    model_path: str,
    gpu_id: int,
    image_size: int,
    precision: Precision = "bf16",
    revision: str | None = None,
    policy_path: str | None = None,
) -> SimpleScheduler[StagePayload, dict[str, str]]:
    stage = ForecastStage(
        model_path, gpu_id, image_size, precision, revision, policy_path
    )
    stage.warmup()
    return SimpleScheduler(stage.run)
