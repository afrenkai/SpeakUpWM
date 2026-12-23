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
    model_validator,
)
from SpeakUp.models.schema import EncoderConfig


def normalize_username(value: str) -> str | None:
    """Trim and lowercase the username, or return None if invalid."""
    cleaned = value.strip().lower()
    return cleaned if fullmatch(r"[a-z0-9][a-z0-9_.-]{2,63}", cleaned) else None


class PasswordSettings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    session_secret: SecretStr
    password_hashes: dict[str, SecretStr] = Field(default_factory=dict)

    @field_validator("session_secret")
    @classmethod
    def validate_secret(cls, secret: SecretStr) -> SecretStr:
        """
        Check the session key length.

        Raises:
            ValueError: If the key is shorter than 32 characters.
        """
        if len(secret.get_secret_value()) < 32:
            raise ValueError("The session secret must be at least 32 characters.")
        return secret

    @field_validator("password_hashes")
    @classmethod
    def validate_accounts(cls, accounts: dict[str, SecretStr]) -> dict[str, SecretStr]:
        """
        Check for normalized usernames and Argon2id hashes.

        Raises:
            ValueError: If a username or password hash is malformed.
        """
        for username, password_hash in accounts.items():
            if normalize_username(username) != username or not password_hash.get_secret_value().startswith(
                "$argon2id$"
            ):
                raise ValueError("Account configuration requires normalized usernames and Argon2id hashes.")
        return accounts

    @classmethod
    def from_environment(cls) -> Self:
        """
        Read auth settings from the environment.

        Raises:
            ValueError: If the supplied authentication configuration is invalid.
        """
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
    world_path: str | None = None
    world_revision: str | None = None
    policy_path: str | None = None
    policy_revision: str | None = None
    precision: Precision = "bf16"
    image_size: int = Field(default=384, ge=1)
    cache_path: Path = Path("/cache")
    cache_volume: str = "speakup-cache"
    data_path: Path = Path("/data")
    data_volume: str = "speakup-demo-data"
    max_clip_bytes: int = 32 * 1024 * 1024

    @model_validator(mode="after")
    def validate_policy_models(self) -> Self:
        """
        Require both model paths when camera control is enabled.

        Raises:
            ValueError: If only one of the actor and world model paths was supplied.
        """
        if bool(self.policy_path) != bool(self.world_path):
            raise ValueError("Set SPEAKUP_POLICY_PATH and SPEAKUP_WORLD_PATH together.")
        return self

    @classmethod
    def from_environment(cls) -> Self:
        """Read deployment settings from the environment."""
        return cls.model_validate(
            {
                field: os.environ[name]
                for field in (
                    "model_path",
                    "model_revision",
                    "world_path",
                    "world_revision",
                    "policy_path",
                    "policy_revision",
                    "precision",
                    "image_size",
                )
                if (name := f"SPEAKUP_{field.upper()}") in os.environ
            }
        )


class ForecastOptions(BaseModel):
    """Playback start in seconds, Euler integration steps, random seed and comparison flag."""

    start: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    steps: int = Field(default=8, ge=1, le=16)
    seed: int = Field(default=0, ge=0, le=2**63 - 1)
    compare: bool = False


class ForecastSubmission(NamedTuple):
    """Run ID and actual start time."""

    run_id: UUID
    start: float


class ForecastWorker(Protocol):
    """Submit forecasts and poll by call ID. Pending calls return None and failed calls raise an exception."""

    async def prepare(self, clip: bytes, start: float | None, encoder: EncoderConfig) -> tuple[bytes, float] | str:
        """Return serialized observations and a start time in seconds, or a displayable error."""
        ...

    async def submit(self, context: bytes, options: ForecastOptions) -> str:
        """Queue a job and return its ID."""
        ...

    async def result(self, call_id: str) -> bytes | None:
        """Return bytes when ready, otherwise None."""
        ...

    async def cancel(self, call_id: str) -> None:
        """Cancel a job by ID."""
        ...

    async def commit(self) -> None:
        """Flush pending writes."""
        ...


class ForecastRun(BaseModel):
    """Saved run and worker status."""

    run_id: UUID
    filename: str
    created_at: datetime
    model: str
    options: ForecastOptions
    status: Literal["queued", "complete", "failed"]
    call_id: str


class ForecastMode(StrEnum):
    """Which forecast to display."""

    stereo = "stereo"
    muted = "muted"
    vjepa = "vjepa"


class LatentPanel(TypedDict):
    """Frame strip and optional turn angle."""

    title: str
    grid_size: int
    frame_count: int
    preview_png: str
    action: int | None
    action_source: str | None
    turn_degrees: float | None


class LatentPreview(TypedDict):
    """Frame strips and per-frame audio feature levels for the browser player."""

    panels: list[LatentPanel]
    steps: int
    steps_per_second: int
    audio_levels: list[list[float]]
    audio_max: float


class HubEncoderConfig(BaseModel):
    """Encoder section of the Hub config."""

    encoder: EncoderConfig


class CameraSettings(BaseModel):
    """Replay camera settings."""

    image_size: int = 256
    field_of_view_degrees: float = 76.0
    action_degrees: tuple[float, float, float] = (-48.0, 0.0, 48.0)
    forecast_seconds: float = 0.4


class PanoramaSample(BaseModel):
    """Camera heading, cutoff time and audio channel order for a panorama."""

    cutoff: float = 1.0
    heading: float = 0.0
    panorama_size: tuple[int, int] = (360, 720)
    channel_order: tuple[int, int, int, int] = (0, 2, 3, 1)


class PlaybackPreset(BaseModel):
    """Demo clip with preset options."""

    slug: str
    title: str
    settings: dict[str, str]
    description: str
    endpoint: str
    start: float = 0.0
    steps: int = 8
    seed: int = 0


class ReplayAssets(BaseModel):
    """Local replay files."""

    directory: Path

    def footage(self) -> Mapping[str, Path]:
        """Look up replay files by name."""
        return {
            "ambulance": self.directory / "ambulance.mp4",
            "ambulance-policy": self.directory / "ambulance-policy.mp4",
            "top-hut": self.directory / "top-hut.mp4",
            "ambulance-latent-comparison": self.directory / "ambulance-demo.mp4",
            "hut-latent-stream": self.directory / "top-hut-latent-stream.mp4",
            "hut-demo": self.directory / "top-hut-pov.mp4",
            "ambulance-demo": self.directory / "RbgxpagCY_c_2.mp4",
            "opening": self.directory / "opening.webp",
            "left": self.directory / "left.webp",
            "center": self.directory / "center.webp",
            "right": self.directory / "right.webp",
        }

    def hut(self) -> PlaybackPreset:
        """Settings for the gameplay clip."""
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
        """Return presets with footage available on disk."""
        cutoff = PanoramaSample().cutoff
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
