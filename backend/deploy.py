from __future__ import annotations
import os
from asyncio import to_thread
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import modal
from backend.schema import (
    DeploymentSettings,
    ForecastJob,
    ForecastOptions,
    PasswordSettings,
    ReplayAssets,
    ReplayJob,
    TurnBundle,
)
from configs.schema import EncoderConfig


def source_image(
    image: modal.Image, project: Path, environment: dict[str, str]
) -> modal.Image:
    return (
        image.env({**environment, "PYTHONPATH": "/opt/speakup"})
        .add_local_dir(
            project / "backend",
            "/opt/speakup/backend",
            ignore=~modal.FilePatternMatcher("*.py"),
        )
        .add_local_dir(
            project / "configs",
            "/opt/speakup/configs",
            ignore=~modal.FilePatternMatcher("schema.py"),
        )
        .add_local_file(
            project / "stage2" / "configs" / "schema.py",
            "/opt/speakup/stage2/configs/schema.py",
        )
        .add_local_file(
            project / "stage2" / "data" / "panoramic_turn.py",
            "/opt/speakup/stage2/data/panoramic_turn.py",
        )
    )


def dependency_constraints(
    image: modal.Image, project: Path, platform: str
) -> modal.Image:
    directory = project / "backend"
    return image.add_local_file(
        directory / "common-constraints.txt",
        "/tmp/speakup-common-constraints.txt",
        copy=True,
    ).add_local_file(
        directory / f"{platform}-constraints.txt",
        "/tmp/speakup-constraints.txt",
        copy=True,
    )


def cpu_image_for(project: Path, environment: dict[str, str]) -> modal.Image:
    base = modal.Image.debian_slim(python_version="3.12.16").apt_install("ffmpeg")
    image = dependency_constraints(base, project, "cpu").uv_pip_install(
        requirements=[str(project / "backend" / "cpu-requirements.txt")],
        extra_index_url="https://download.pytorch.org/whl/cpu",
        extra_options=(
            "--index-strategy unsafe-best-match --constraint /tmp/speakup-common-constraints.txt "
            "--constraint /tmp/speakup-constraints.txt"
        ),
    )
    return (
        source_image(image, project, environment)
        .add_local_dir(project / "frontend", "/opt/speakup/frontend")
        .add_local_dir(
            project / "utils",
            "/opt/speakup/utils",
            ignore=~modal.FilePatternMatcher("example_read.py"),
        )
    )


def gpu_image_for(
    project: Path, settings: DeploymentSettings, environment: dict[str, str]
) -> modal.Image:
    image = (
        dependency_constraints(
            modal.Image.from_registry("lmsysorg/sglang:v0.5.22"), project, "gpu"
        )
        .add_local_file(
            project / "backend" / "requirements.txt",
            "/tmp/speakup-requirements.txt",
            copy=True,
        )
        .add_local_file(
            project / "backend" / "overrides.txt",
            "/tmp/speakup-overrides.txt",
            copy=True,
        )
        .run_commands(
            "install -d -m 0700 /tmp/speakup-outlines",
            "uv pip install --python /opt/sglang/bin/python --prerelease allow "
            "--overrides /tmp/speakup-overrides.txt --constraint /tmp/speakup-common-constraints.txt "
            "--constraint /tmp/speakup-constraints.txt "
            "-r /tmp/speakup-requirements.txt",
        )
        .env(
            {
                "HF_HOME": f"{settings.cache_path}/huggingface",
                "TORCH_HOME": f"{settings.cache_path}/torch",
                "FLASHINFER_WORKSPACE_BASE": str(settings.cache_path),
                "TORCHINDUCTOR_CACHE_DIR": f"{settings.cache_path}/torchinductor",
                "TRITON_CACHE_DIR": f"{settings.cache_path}/triton",
                "OUTLINES_CACHE_DIR": "/tmp/speakup-outlines",
                "TORCHINDUCTOR_COMPILE_THREADS": "1",
                "MAX_JOBS": "8",
            }
        )
        .run_commands(
            "uv pip install --python /opt/sglang/bin/python uv==0.13.10",
            "/opt/sglang/bin/uv python install 3.12.16",
            "/opt/sglang/bin/uv venv --allow-existing --python 3.12.16 /opt/sglang",
            "install -d /opt/speakup/configs /opt/speakup/models /opt/speakup/utils "
            "&& touch /opt/speakup/configs/__init__.py "
            "/opt/speakup/models/__init__.py /opt/speakup/utils/__init__.py",
        )
        .run_commands(
            "git clone --quiet --depth 1 https://github.com/facebookresearch/vjepa2.git /opt/vjepa2",
            "sed -i -e 's/from timm.models.layers import/from timm.layers import/' "
            "-e '/import torch.nn.functional as F/a from torch.nn.attention import SDPBackend, sdpa_kernel' "
            "-e 's/torch.backends.cuda.sdp_kernel()/sdpa_kernel([SDPBackend.FLASH_ATTENTION, "
            "SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH], set_priority=True)/' "
            "/opt/vjepa2/src/models/utils/modules.py /opt/vjepa2/app/vjepa_2_1/models/utils/modules.py",
        )
    )
    return (
        source_image(image, project, environment)
        .add_local_file(
            project / "stage2" / "models" / "real_turn.py",
            "/opt/speakup/stage2/models/real_turn.py",
        )
        .add_local_dir(
            project / "stage2",
            "/opt/speakup/stage2",
            ignore=~modal.FilePatternMatcher(
                "configs/policy.py", "models/spatial.py", "models/transition.py"
            ),
        )
        .add_local_dir(
            project / "models",
            "/opt/speakup/models",
            ignore=~modal.FilePatternMatcher(
                "encoders.py",
                "speakup.py",
                "world_model.py",
            ),
        )
        .add_local_dir(
            project / "utils",
            "/opt/speakup/utils",
            ignore=~modal.FilePatternMatcher("hub.py", "hub_types.py"),
        )
    )


project = Path(__file__).resolve().parent.parent
settings = DeploymentSettings.from_environment()
model_environment = {
    name: os.environ[name]
    for name in (
        "SPEAKUP_MODEL_PATH",
        "SPEAKUP_MODEL_REVISION",
        "SPEAKUP_PRECISION",
        "SPEAKUP_IMAGE_SIZE",
        "SPEAKUP_POLICY_PATH",
        "HF_HUB_OFFLINE",
    )
    if name in os.environ
}
cpu_image = cpu_image_for(project, {**model_environment, "HF_HOME": f"{settings.cache_path}/huggingface"})
gpu_image = gpu_image_for(project, settings, model_environment)

with cpu_image.imports():
    from fastapi import FastAPI
    from backend.ambulance_media import prepare_ambulance_observation
    from backend.media import InvalidClip, prepare_context
    from backend.model_cache import load_encoder_config
    from backend.runs import AmbulanceReplay
    from backend.server import create_app

with gpu_image.imports():
    from sglang_omni.config import FactoryArgs, PipelineConfig, StageConfig
    from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
    from backend.model_cache import forecast_snapshot, read_encoder_config, turn_snapshot, vjepa_checkpoint
    from models.encoders import JointEncoder

app = modal.App("SpeakUp")
gpu_app = modal.App("SpeakUp-GPU")
cache_app = modal.App("SpeakUp-Cache")
cache = modal.Volume.from_name(
    settings.cache_volume, environment_name="main", create_if_missing=True
)
data = modal.Volume.from_name(
    settings.data_volume, environment_name="main", create_if_missing=True
)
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
    @modal.enter()
    async def start(self) -> None:
        runtime = DeploymentSettings.from_environment()
        pipeline = PipelineConfig(
            model_path=runtime.model_path,
            stages=[
                StageConfig(
                    name="forecast",
                    process="forecast",
                    factory_path="backend.inference.create_forecast_stage",
                    factory=FactoryArgs(
                        image_size=runtime.image_size,
                        precision=runtime.precision,
                        revision=runtime.model_revision,
                        policy_path=(
                            str(runtime.policy_path)
                            if runtime.policy_path is not None
                            else None
                        ),
                    ),
                    gpu=0,
                    terminal=True,
                )
            ],
        )
        self.runner = MultiProcessPipelineRunner(pipeline)
        await self.runner.start(timeout=1650)
        await cache.commit.aio()

    @modal.method()
    async def generate(self, context: bytes, options: dict[str, object]) -> bytes:
        return await self.submit(context, ForecastOptions.model_validate(options))

    @modal.method()
    async def replay(self, context: bytes) -> bytes:
        return await self.submit(context, None)

    async def submit(self, context: bytes, options: ForecastOptions | None) -> bytes:
        with TemporaryDirectory(prefix="speakup-gpu-") as directory:
            job = (
                ReplayJob(directory=Path(directory))
                if options is None
                else ForecastJob(directory=Path(directory), options=options)
            )
            await to_thread(job.context_path.write_bytes, context)
            await self.runner.coordinator.submit(
                uuid4().hex, job.model_dump(mode="json")
            )
            if options is None:
                await cache.commit.aio()
            return await to_thread(job.output_path.read_bytes)

    @modal.exit()
    async def shutdown(self) -> None:
        await self.runner.stop()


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
    runtime = DeploymentSettings.from_environment()
    snapshot = forecast_snapshot(runtime.model_path, runtime.model_revision)
    encoder = read_encoder_config(snapshot / "config.json")
    JointEncoder(encoder)
    if runtime.model_path == TurnBundle().base_model:
        turn_snapshot()
    vjepa_checkpoint()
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
    encoder = EncoderConfig.model_validate_json(encoder_json)
    with TemporaryDirectory(prefix="speakup-decode-") as directory:
        path = Path(directory) / "clip"
        path.write_bytes(payload)
        try:
            prepared, resolved_start = prepare_context(path, start, encoder)
        except InvalidClip as error:
            yield str(error)
            return
    yield resolved_start
    chunk_bytes = 512 * 1024
    for offset in range(0, len(prepared), chunk_bytes):
        yield prepared[offset : offset + chunk_bytes]


class ModalForecastWorker:
    def __init__(self) -> None:
        self.gpu = ForecastGPU()

    async def prepare(self, clip: bytes, start: float | None, encoder: EncoderConfig) -> tuple[bytes, float] | str:
        prepared = bytearray()
        resolved_start: float | None = None
        async for chunk in decode_clip.remote_gen.aio(
            clip, start, encoder.model_dump_json()
        ):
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
        call = await self.gpu.generate.spawn.aio(context, options.model_dump())
        return call.object_id

    async def submit_replay(self, context: bytes) -> str:
        call = await self.gpu.replay.spawn.aio(context)
        return call.object_id

    async def prepare_replay(self, movie: Path) -> bytes:
        return await to_thread(prepare_ambulance_observation, movie)

    async def result(self, call_id: str) -> bytes | None:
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
        await modal.FunctionCall.from_id(call_id).cancel.aio()

    async def commit(self) -> None:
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
    runtime = DeploymentSettings.from_environment()
    login = PasswordSettings.from_environment()
    encoder = load_encoder_config(
        runtime.model_path, runtime.model_revision
    ).model_copy(update={"image_size": runtime.image_size})
    worker = ModalForecastWorker()
    assets = ReplayAssets(directory=runtime.data_path / "replay_assets")
    replay = (
        AmbulanceReplay(assets, runtime.data_path, worker)
        if runtime.model_path == TurnBundle().base_model
        and assets.footage()["ambulance-demo"].is_file()
        else None
    )
    return create_app(
        runtime,
        login,
        encoder,
        worker,
        frontend_path=Path("/opt/speakup/frontend"),
        replay=replay,
    )
