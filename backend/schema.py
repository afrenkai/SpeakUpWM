import os
from collections.abc import Mapping
from datetime import datetime
from enum import StrEnum
from json import JSONDecodeError, loads
from pathlib import Path
from re import fullmatch
from typing import Literal, NamedTuple, Protocol, Self, TypedDict
from uuid import UUID
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
)
from configs.schema import EncoderConfig

#lololol
def normalize_username(value: str) -> str | None:
    cleaned = value.strip().lower()
    return cleaned if fullmatch(r"[a-z0-9][a-z0-9_.-]{2,63}", cleaned) else None


class PasswordSettings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    session_secret: SecretStr
    password_hashes: dict[str, SecretStr] = Field(default_factory=dict)

    @field_validator("session_secret")
    @classmethod
    def validate_secret(cls, secret: SecretStr) -> SecretStr:
        if len(secret.get_secret_value()) < 32:
            raise ValueError("The session secret must be at least 32 characters.")
        return secret

    @field_validator("password_hashes")
    @classmethod
    def validate_accounts(cls, accounts: dict[str, SecretStr]) -> dict[str, SecretStr]:
        for username, password_hash in accounts.items():
            if normalize_username(
                username
            ) != username or not password_hash.get_secret_value().startswith(
                "$argon2id$"
            ):
                raise ValueError(
                    "Account configuration requires normalized usernames and Argon2id hashes."
                )
        return accounts

    @classmethod
    def from_environment(cls) -> Self:
        try:
            accounts = loads(os.environ.get("SPEAKUP_PASSWORD_HASHES", "{}"))
            return cls.model_validate(
                {
                    "password_hashes": accounts,
                    "session_secret": os.environ["SPEAKUP_SESSION_SECRET"],
                }
            )
        except (JSONDecodeError, KeyError, ValidationError):
            raise ValueError("Invalid password authentication configuration.") from None


type Precision = Literal["bf16", "fp8"]


class DeploymentSettings(BaseModel):
    model_path: str = "afrenkai/speakup"
    model_revision: str | None = None
    precision: Precision = "bf16"
    image_size: int = Field(default=384, ge=1)
    policy_path: Path | None = None
    cache_path: Path = Path("/cache")
    cache_volume: str = "speakup-cache"
    data_path: Path = Path("/data")
    data_volume: str = "speakup-demo-data"
    max_clip_bytes: int = 32 * 1024 * 1024

    @classmethod
    def from_environment(cls) -> Self:
        return cls.model_validate(
            {
                field: os.environ[name]
                for field in (
                    "model_path",
                    "model_revision",
                    "precision",
                    "image_size",
                    "policy_path",
                )
                if (name := f"SPEAKUP_{field.upper()}") in os.environ
            }
        )


class ForecastOptions(BaseModel):
    start: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    steps: int = Field(default=8, ge=1, le=16)
    seed: int = Field(default=0, ge=0, le=2**63 - 1)
    compare: bool = False


class ForecastSubmission(NamedTuple):
    run_id: UUID
    start: float


class InferenceJob(BaseModel):
    directory: Path

    @property
    def context_path(self) -> Path:
        return self.directory / "context.safetensors"

    @property
    def output_path(self) -> Path:
        return self.directory / "forecast.safetensors"


class ForecastJob(InferenceJob):
    options: ForecastOptions


class ReplayJob(InferenceJob):
    kind: Literal["ambulance"] = "ambulance"


class ForecastWorker(Protocol):

    async def prepare(self, clip: bytes, start: float | None, encoder: EncoderConfig) -> tuple[bytes, float] | str: ...

    async def submit(self, context: bytes, options: ForecastOptions) -> str: ...
    async def result(self, call_id: str) -> bytes | None: ...
    async def cancel(self, call_id: str) -> None: ...
    async def commit(self) -> None: ...


class ForecastRun(BaseModel):
    run_id: UUID
    filename: str
    created_at: datetime
    model: str
    options: ForecastOptions
    status: Literal["queued", "complete", "failed"]
    call_id: str


class ForecastMode(StrEnum):
    stereo = "stereo"
    muted = "muted"
    vjepa = "vjepa"


class LatentPanel(TypedDict):
    title: str
    grid_size: int
    frame_count: int
    preview_png: str
    action: int | None
    action_source: str


class LatentPreview(TypedDict):
    panels: list[LatentPanel]
    steps: int
    steps_per_second: int
    audio_levels: list[list[float]]
    audio_max: float


class HubEncoderConfig(BaseModel):
    encoder: EncoderConfig


class ReplayMode(StrEnum):
    stereo = "stereo"
    video_only = "video_only"
    mono = "mono"
    muted_stereo = "muted_stereo"
    swapped = "swapped"


class TurnBundle(BaseModel):
    base_model: str = "afrenkai/speakup"
    patch_grid: tuple[int, int] = (16, 16)
    video_width: int = 768
    audio_width: int = 2304
    head_width: int = 128
    image_size: int = 256
    field_of_view_degrees: float = 76.0
    action_degrees: tuple[float, float, float] = (-48.0, 0.0, 48.0)
    sample_rate: int = 48000
    context_seconds: float = 1.0
    forecast_seconds: float = 0.4


class AmbulanceSample(BaseModel):
    bundle_repo: str = "afrenkai/speakup-real-av-turn-67"
    cutoff: float = 1.0
    heading: float = 0.0
    panorama_size: tuple[int, int] = (360, 720)


class ReplayDecision(BaseModel):
    mode: ReplayMode
    yaw: float
    logits: tuple[float, float, float]


class ReplayStatus(BaseModel):
    state: Literal["ready", "pending", "complete", "failed"]
    decisions: tuple[ReplayDecision, ...] = ()
    candidate_shape: tuple[int, int, int, int] | None = None


class ReplayWorker(Protocol):
    async def prepare_replay(self, movie: Path) -> bytes: ...
    async def submit_replay(self, context: bytes) -> str: ...
    async def result(self, call_id: str) -> bytes | None: ...
    async def cancel(self, call_id: str) -> None: ...
    async def commit(self) -> None: ...


class PlaybackPreset(BaseModel):
    slug: str
    title: str
    settings: dict[str, str]
    description: str
    endpoint: str
    start: float = 0.0
    steps: int = 8
    seed: int = 0


class ReplayAssets(BaseModel):
    directory: Path

    def footage(self) -> Mapping[str, Path]:
        return {
            name: self.directory / filename
            for name, filename in (
                ("ambulance", "ambulance.mp4"),
                ("top-hut", "top-hut.mp4"),
                ("ambulance-latent-comparison", "ambulance-demo.mp4"),
                ("hut-latent-stream", "top-hut-latent-stream.mp4"),
                ("hut-demo", "top-hut-pov.mp4"),
                ("ambulance-demo", "RbgxpagCY_c_2.mp4"),
                ("opening", "opening.webp"),
                ("left", "left.webp"),
                ("center", "center.webp"),
                ("right", "right.webp"),
            )
        }

    def hut(self) -> PlaybackPreset:
        return PlaybackPreset(
            slug="hut-demo",
            title="Hut demo",
            start=25.2,
            steps=8,
            seed=67,
            settings={
                "Source start": "25.2 s",
                "Cutoff": "28.8 s",
                "Seed": "67",
                "Steps": "8",
            },
            description="Forecast from 3.6 seconds of recorded stereo gameplay.",
            endpoint="/demos/hut",
        )

    def playback_presets(self) -> tuple[PlaybackPreset, ...]:
        cutoff = AmbulanceSample().cutoff
        presets = (
            self.hut(),
            PlaybackPreset(
                slug="ambulance-demo",
                title="Ambulance demo",
                settings={
                    "Cutoff": f"{cutoff:.1f} s",
                },
                description="Forecast from the first second of recorded video and stereo audio.",
                endpoint="/demos/ambulance",
                seed=67,
            ),
        )
        footage = self.footage()
        return tuple(preset for preset in presets if footage[preset.slug].is_file())
