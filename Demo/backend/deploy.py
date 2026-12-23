from __future__ import annotations
import os
from collections.abc import Iterator
from pathlib import Path
import modal
from Demo.backend.schema import (
    DeploymentSettings,
    ForecastOptions,
    HubEncoderConfig,
    PasswordSettings,
    ReplayAssets,
)
from SpeakUp.models.schema import EncoderConfig

settings = DeploymentSettings.from_environment()
environment = {f"SPEAKUP_{name.upper()}": str(value) for name, value in settings.model_dump(exclude_unset=True).items()}
environment["HF_HOME"] = f"{settings.cache_path}/huggingface"
if "HF_HUB_OFFLINE" in os.environ:
    environment["HF_HUB_OFFLINE"] = os.environ["HF_HUB_OFFLINE"]
base = modal.Image.debian_slim(python_version="3.12.16")
common = [
    "modal==1.6.1",
    "beartype==0.22.9",
    "einops==0.8.2",
    "jaxtyping==0.3.11",
    "numpy==2.3.5",
    "safetensors==0.8.0",
    "huggingface-hub==1.33.0",
]
cpu_image = (
    base.apt_install("ffmpeg")
    .uv_pip_install(
        *common,
        "torch==2.14.1+cpu",
        "torchcodec==0.17.0+cpu",
        "fastapi==0.165.0",
        "duckdb==1.5.6",
        "jinja2==3.1.6",
        "pillow==13.0.0",
        "python-multipart==0.0.34",
        "argon2-cffi==25.1.0",
        "itsdangerous==2.2.0",
        extra_index_url="https://download.pytorch.org/whl/cpu",
        extra_options="--index-strategy unsafe-best-match",
    )
    .env(environment)
    .add_local_python_source("SpeakUp", "Demo.backend")
    .add_local_python_source("Demo.frontend", ignore=[])
)
gpu_image = (
    base.apt_install("git", "build-essential")
    .uv_pip_install(
        *common,
        "torch==2.14.1",
        "torchvision==0.29.1",
        "torchaudio==2.11.0",
        "torchao==0.17.0",
        "flash-attn-4==4.0.0b41",
        "nvidia-cutlass-dsl[cu13]==4.8.0",
        "timm==1.0.30",
        "diffusers==0.40.0",
        "transformers==5.19.0",
        "accelerate==1.16.0",
        "scipy==1.18.1",
    )
    .run_commands("git clone --quiet --depth 1 https://github.com/facebookresearch/vjepa2.git /opt/vjepa2")
    .env(
        {
            **environment,
            "TORCH_HOME": f"{settings.cache_path}/torch",
            "TORCHINDUCTOR_CACHE_DIR": f"{settings.cache_path}/torchinductor",
            "TRITON_CACHE_DIR": f"{settings.cache_path}/triton",
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
            "MAX_JOBS": "8",
        }
    )
    .add_local_python_source("SpeakUp", "Demo.backend")
)

with cpu_image.imports():
    from fastapi import FastAPI
    from huggingface_hub import hf_hub_download
    from Demo.backend.media import InvalidClip, prepare_context
    from Demo.backend.server import create_app

with gpu_image.imports():
    from Demo.backend.comparison import VJepa
    from Demo.backend.inference import ForecastStage
    from Demo.backend.policy import forecast_snapshot
    from SpeakUp.models.encoders import JointEncoder

app = modal.App("SpeakUp")
gpu_app = modal.App("SpeakUp-GPU")
cache_app = modal.App("SpeakUp-Cache")
cache = modal.Volume.from_name(settings.cache_volume, environment_name="main", create_if_missing=True)
data = modal.Volume.from_name(settings.data_volume, environment_name="main", create_if_missing=True)
huggingface = modal.Secret.from_name("huggingface-secret", environment_name="main")


@gpu_app.cls(
    image=gpu_image,
    gpu="H100:1",
    cpu=8,
    memory=16384,
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    startup_timeout=1800,
    timeout=300,
    volumes={str(settings.cache_path): cache},
    secrets=[huggingface],
)
class ForecastGPU:
    """Keep the model on the GPU between requests."""

    @modal.enter()
    def start(self) -> None:
        """Load weights on container startup."""
        self.stage = ForecastStage(DeploymentSettings.from_environment())
        self.stage.warmup()
        cache.commit()

    @modal.method()
    def generate(self, context: bytes, options: dict[str, object]) -> bytes:
        """Run a forecast and serialize the tensors."""
        return self.stage.generate(context, ForecastOptions.model_validate(options))


app.include(gpu_app)


@cache_app.function(
    image=gpu_image,
    cpu=4,
    memory=8192,
    timeout=1800,
    max_containers=1,
    volumes={str(settings.cache_path): cache},
    secrets=[huggingface],
    include_source=False,
)
def warm_cache() -> None:
    """Download weights for offline runs."""
    runtime = DeploymentSettings.from_environment()
    snapshot = forecast_snapshot(runtime.model_path, runtime.model_revision)
    if runtime.policy_path and runtime.world_path:
        forecast_snapshot(runtime.world_path, runtime.world_revision)
        forecast_snapshot(runtime.policy_path, runtime.policy_revision)
    encoder = HubEncoderConfig.model_validate_json((snapshot / "config.json").read_text()).encoder
    JointEncoder(encoder)
    VJepa.from_hub("cpu", encoder.total_frames, encoder.context_frames)
    cache.commit()


@app.function(
    image=cpu_image,
    cpu=2,
    memory=2048,
    timeout=30,
    max_containers=2,
    single_use_containers=True,
    restrict_modal_access=True,
    block_network=True,
    include_source=False,
    _experimental_restrict_output=True,
)
def decode_clip(payload: bytes, start: float | None, encoder_json: str) -> Iterator[bytes | float | str]:
    """
    Stream the start time and tensor chunks, or a message explaining why decoding failed.

    @param: payload - Uploaded media bytes. (bytes)
    @param: start - Start in seconds, or None for the earliest usable time. (float | None)
    @param: encoder_json - Serialized encoder settings. (str)

    Yields:
        bytes | float | str - Resolved timestamp followed by tensor chunks, or a single error message.
    """
    encoder = EncoderConfig.model_validate_json(encoder_json)
    try:
        prepared, resolved_start = prepare_context(payload, start, encoder)
    except InvalidClip as error:
        yield str(error)
        return
    yield resolved_start
    chunk_bytes = 512 * 1024
    for offset in range(0, len(prepared), chunk_bytes):
        yield prepared[offset : offset + chunk_bytes]


class ModalForecastWorker:
    """Track Modal jobs across requests by call ID."""

    def __init__(self) -> None:
        """Get a handle to the GPU worker."""
        self.gpu = ForecastGPU()

    async def prepare(self, clip: bytes, start: float | None, encoder: EncoderConfig) -> tuple[bytes, float] | str:
        """
        Collect the decoded clip from the worker.

        @param: clip - Uploaded media bytes. (bytes)
        @param: start - Requested offset in seconds, or None for automatic selection. (float | None)
        @param: encoder - Frame dimensions, rates and observation length. (EncoderConfig)

        Returns:
            tuple[bytes, float] | str - Tensor bytes and resolved timestamp, or a rejection message.

        Raises:
            ValueError: If decoded tensors exceed the transfer limit.
        """
        prepared = bytearray()
        resolved_start: float | None = None
        async for chunk in decode_clip.remote_gen.aio(clip, start, encoder.model_dump_json()):
            if isinstance(chunk, str):
                return chunk
            if isinstance(chunk, float):
                resolved_start = chunk
                continue
            if len(prepared) + len(chunk) > settings.max_clip_bytes:
                raise ValueError("Prepared clip exceeds the transfer limit.")
            prepared.extend(chunk)
        assert resolved_start is not None
        return bytes(prepared), resolved_start

    async def submit(self, context: bytes, options: ForecastOptions) -> str:
        """Start a job and return its call ID."""
        call = await self.gpu.generate.spawn.aio(context, options.model_dump())
        return call.object_id

    async def result(self, call_id: str) -> bytes | None:
        """Poll without blocking. Return None while the GPU job is running."""
        try:
            return await modal.FunctionCall.from_id(call_id).get.aio(timeout=0)
        except (
            modal.exception.OutputExpiredError,
            modal.exception.FunctionTimeoutError,
        ):
            raise
        except (
            TimeoutError,
            modal.exception.TimeoutError,
            modal.exception.ConnectionError,
        ):
            return None

    async def cancel(self, call_id: str) -> None:
        """Cancel the Modal call."""
        await modal.FunctionCall.from_id(call_id).cancel.aio()

    async def commit(self) -> None:
        """Flush the shared volume."""
        await data.commit.aio()


@app.function(
    image=cpu_image,
    cpu=2,
    memory=4096,
    max_containers=1,
    startup_timeout=120,
    volumes={str(settings.data_path): data, str(settings.cache_path): cache},
    secrets=[
        huggingface,
        modal.Secret.from_name(
            os.environ.get("SPEAKUP_AUTH_XID", "speakup-auth-unconfigured"),
            environment_name="main",
            required_keys=["SPEAKUP_SESSION_SECRET"],
        ),
    ],
)
@modal.concurrent(max_inputs=4)
@modal.asgi_app()
def web() -> FastAPI:
    """Build the web app with any available replays."""
    runtime = DeploymentSettings.from_environment()
    login = PasswordSettings.from_environment()
    config = Path(hf_hub_download(runtime.model_path, "config.json", revision=runtime.model_revision))
    encoder = HubEncoderConfig.model_validate_json(config.read_text()).encoder.model_copy(
        update={"image_size": runtime.image_size}
    )
    worker = ModalForecastWorker()
    assets = ReplayAssets(directory=runtime.data_path / "replay_assets")
    replay_assets = assets if assets.footage()["ambulance-demo"].is_file() else None
    return create_app(runtime, login, encoder, worker, replay_assets=replay_assets)
