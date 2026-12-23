from asyncio import Lock, Semaphore, to_thread
from base64 import b64encode
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from importlib.resources import files
from io import BytesIO
from math import isqrt, sqrt
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from time import monotonic
from typing import Annotated
from urllib.parse import parse_qs
from uuid import UUID
import numpy as np
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from beartype import beartype
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from jaxtyping import Float32, TypeCheckError, UInt8, jaxtyped
from PIL import Image
from pydantic import ValidationError
from safetensors import SafetensorError, safe_open
from starlette.datastructures import UploadFile
from starlette.middleware.base import RequestResponseEndpoint
from starlette.middleware.sessions import SessionMiddleware
from starlette.staticfiles import StaticFiles
from Demo.backend.media import prepare_panorama_context
from Demo.backend.runs import ForecastQueue, RunStore
from Demo.backend.schema import (
    CameraSettings,
    DeploymentSettings,
    ForecastMode,
    ForecastOptions,
    ForecastWorker,
    LatentPanel,
    LatentPreview,
    PanoramaSample,
    PasswordSettings,
    ReplayAssets,
    normalize_username,
)
from SpeakUp.models.schema import EncoderConfig


def create_app(
    settings: DeploymentSettings,
    login: PasswordSettings,
    encoder: EncoderConfig,
    worker: ForecastWorker,
    *,
    frontend_path: Path | None = None,
    replay_assets: ReplayAssets | None = None,
) -> FastAPI:
    """
    Build the FastAPI app around a forecast worker.

    The upload and polling requests must use the same signed-in session.
    """
    store = RunStore(settings.data_path)
    access = DemoSession(store, worker.commit)
    queue = ForecastQueue(settings, encoder, store, worker)
    frontend = frontend_path if frontend_path is not None else files("Demo.frontend")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Load active accounts at startup."""
        access.active_accounts = await to_thread(store.initialize, login.password_hashes)
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        SessionMiddleware,
        secret_key=login.session_secret.get_secret_value(),
        session_cookie="__Host-speakup",
        https_only=True,
        same_site="lax",
        max_age=8 * 60 * 60,
    )
    app.mount("/static", StaticFiles(directory=frontend / "static"), name="static")
    app.include_router(access.router())
    templates = Jinja2Templates(directory=frontend / "templates")
    app.include_router(
        demo_router(
            settings,
            access,
            queue,
            templates,
            replay_assets=replay_assets,
        )
    )
    if replay_assets is not None:
        app.include_router(replay_router(access, templates, replay_assets))

    @app.middleware("http")
    async def security_headers(request: Request, call_next: RequestResponseEndpoint) -> Response:
        """Set cache and security headers."""
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Strict-Transport-Security"] = "max-age=31536000"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; media-src 'self' blob:; "
            "base-uri 'none'; object-src 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        return response

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Report readiness and model path."""
        return {"status": "ready", "model": settings.model_path}

    @app.post("/predict", status_code=202)
    async def predict(request: Request, options: Annotated[ForecastOptions, Query()]) -> dict[str, str]:
        """Submit a clip and return a URL the client can poll for the forecast."""
        account_xid = access.require_write(request)
        submission = await queue.submit(account_xid, "Uploaded clip", request.stream(), options)
        run_id = submission.run_id
        return {"run_id": str(run_id), "result": f"/predict/{run_id}"}

    @app.get("/predict/{run_id}", response_class=Response)
    async def result(request: Request, run_id: UUID) -> Response:
        """
        Return HTTP 202 while the worker runs and serve the tensor file once it finishes.

        Raises:
            HTTPException: If the run is unavailable or failed.
        """
        account_xid = access.require_user(request)
        runs = await queue.recent(account_xid, run_id)
        if not runs:
            raise HTTPException(404, "Forecast unavailable.")
        status = runs[0].status
        if status == "queued":
            return JSONResponse({"status": status}, status_code=202)
        if status == "failed":
            raise HTTPException(409, "Forecast failed. Submit a new clip.")
        artifact = store.artifact(account_xid, run_id)
        return FileResponse(artifact, media_type="application/octet-stream", filename=artifact.name)

    return app


class DemoSession:
    """Manage signed-in accounts, CSRF tokens and the shared login attempt limit."""

    def __init__(self, runs: RunStore, commit: Callable[[], Awaitable[None]]) -> None:
        """Set up account storage and password checks."""
        self.runs = runs
        self.commit = commit
        self.hasher = PasswordHasher()
        self.dummy_hash = self.hasher.hash(token_urlsafe(32))
        self.attempts: deque[float] = deque()
        self.verification_slots = Semaphore(2)
        self.registration_lock = Lock()
        self.active_accounts: frozenset[UUID] = frozenset()

    def user(self, request: Request) -> UUID | None:
        """Return the current account ID, or None for guests."""
        account = request.session.get("account_xid")
        if not isinstance(account, str):
            return None
        try:
            account_xid = UUID(account)
        except ValueError:
            return None
        return account_xid if account_xid in self.active_accounts else None

    def require_user(self, request: Request) -> UUID:
        """
        Return the signed-in user's account ID.

        Raises:
            HTTPException: If the session has no active account.
        """
        account_xid = self.user(request)
        if account_xid is None:
            raise HTTPException(401, "Sign in to continue.")
        return account_xid

    def csrf_token(self, request: Request) -> str:
        """Reuse the session token or create one."""
        token = request.session.get("csrf")
        if not isinstance(token, str):
            token = token_urlsafe(32)
            request.session["csrf"] = token
        return token

    def check_csrf(self, request: Request, submitted: str) -> None:
        """
        Reject missing or mismatched tokens.

        Raises:
            HTTPException: If the submitted token is missing or does not match.
        """
        token = request.session.get("csrf")
        if not isinstance(token, str) or not compare_digest(token.encode(), submitted.encode()):
            raise HTTPException(403, "Reload the page and try again.")

    def require_write(self, request: Request) -> UUID:
        """
        Check the session and CSRF header.

        Raises:
            HTTPException: If authentication or token validation failed.
        """
        account_xid = self.require_user(request)
        self.check_csrf(request, request.headers.get("X-CSRF-Token", ""))
        return account_xid

    def check_account_budget(self) -> None:
        """
        Allow up to 20 login or signup attempts per minute across all users.

        Raises:
            HTTPException: If the rolling attempt limit has been reached.
        """
        now = monotonic()
        while self.attempts and self.attempts[0] <= now - 60:
            self.attempts.popleft()
        if len(self.attempts) >= 20:
            raise HTTPException(
                429,
                "Too many account requests. Try again in a minute.",
                headers={"Retry-After": "60"},
            )
        self.attempts.append(now)

    def verify_password(self, username: str | None, password: str) -> UUID | None:
        """Return the account ID if the password matches."""
        credentials = self.runs.credentials(username)
        account_xid, password_hash = credentials or (None, self.dummy_hash)
        try:
            self.hasher.verify(password_hash, password)
        except (InvalidHashError, VerificationError):
            return None
        return account_xid

    def sign_in(self, request: Request, account_xid: UUID) -> RedirectResponse:
        """Reset the session and redirect home."""
        request.session.clear()
        request.session.update(account_xid=str(account_xid), csrf=token_urlsafe(32))
        return RedirectResponse("/", status_code=303)

    def router(self) -> APIRouter:
        """Build the login, signup and logout routes."""
        router = APIRouter()

        @router.post("/login")
        async def login(request: Request) -> Response:
            """Check credentials and redirect home."""
            fields = await read_account_form(request)
            self.check_csrf(request, fields["csrf"])
            self.check_account_budget()
            username = normalize_username(fields["username"])
            password = fields["password"]
            if not 1 <= len(password) <= 256:
                return RedirectResponse("/?login=failed", status_code=303)
            async with self.verification_slots:
                account_xid = await to_thread(self.verify_password, username, password)
            if account_xid is None or account_xid not in self.active_accounts:
                return RedirectResponse("/?login=failed", status_code=303)
            return self.sign_in(request, account_xid)

        @router.post("/register")
        async def register(request: Request) -> Response:
            """Create the account and sign in."""
            fields = await read_account_form(request)
            self.check_csrf(request, fields["csrf"])
            if self.user(request) is not None:
                return RedirectResponse("/", status_code=303)
            self.check_account_budget()
            username = normalize_username(fields["username"])
            password = fields["password"]
            if username is None or not 15 <= len(password) <= 256:
                return RedirectResponse("/?register=invalid", status_code=303)
            async with self.verification_slots:
                password_hash = await to_thread(self.hasher.hash, password)
            async with self.registration_lock:
                account_xid = await to_thread(self.runs.register, username, password_hash)
                if account_xid is None:
                    return RedirectResponse("/?register=taken", status_code=303)
                self.active_accounts |= {account_xid}
                await self.commit()
            return self.sign_in(request, account_xid)

        @router.post("/logout")
        async def logout(request: Request) -> Response:
            """Clear the session and reload."""
            self.require_write(request)
            request.session.clear()
            return Response(headers={"HX-Redirect": "/"})

        return router


async def read_account_form(request: Request) -> dict[str, str]:
    """
    Parse the form and reject duplicate fields.

    Raises:
        HTTPException: If the body is oversized, malformed, duplicated or in the wrong format.
    """
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type != "application/x-www-form-urlencoded":
        raise HTTPException(415, "Use the account form.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 4096:
            raise HTTPException(413, "Account form is too large.")
        body.extend(chunk)
    try:
        fields = parse_qs(
            body.decode("ascii"),
            keep_blank_values=True,
            errors="strict",
            max_num_fields=3,
        )
    except ValueError:
        raise HTTPException(400, "Use the account form.") from None
    if fields.keys() != {"username", "password", "csrf"} or any(len(values) != 1 for values in fields.values()):
        raise HTTPException(400, "Use the account form.")
    return {name: values[0] for name, values in fields.items()}


async def upload_chunks(clip: UploadFile) -> AsyncIterator[bytes]:
    """Read the upload in chunks."""
    while chunk := await clip.read(1024 * 1024):
        yield chunk


async def source_chunks(path: Path) -> AsyncIterator[bytes]:
    """Stream a local clip without blocking the event loop."""
    with path.open("rb") as stream:
        while chunk := await to_thread(stream.read, 1024 * 1024):
            yield chunk


def demo_router(
    settings: DeploymentSettings,
    access: DemoSession,
    queue: ForecastQueue,
    templates: Jinja2Templates,
    *,
    replay_assets: ReplayAssets | None,
) -> APIRouter:
    """Build the routes for uploads, demos and run history."""
    router = APIRouter()
    playback_presets = (
        {} if replay_assets is None else {preset.endpoint: preset for preset in replay_assets.playback_presets()}
    )

    async def render_runs(request: Request, account_xid: UUID, *, message: str = "", status: int = 200) -> Response:
        """Render the updated run list."""
        runs = await queue.recent(account_xid)
        return templates.TemplateResponse(
            request,
            "runs.html",
            {"runs": runs, "message": message, "failed": status >= 400},
            status_code=status,
        )

    @router.get("/")
    async def home(request: Request) -> Response:
        """Show the available demos."""
        account_xid = access.user(request)
        runs = [] if account_xid is None else await queue.recent(account_xid)
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "signed_in": account_xid is not None,
                "runs": runs,
                "csrf": access.csrf_token(request),
                "login_failed": request.query_params.get("login") == "failed",
                "registration": request.query_params.get("register"),
                "model": settings.model_path,
                "forecast_image_size": queue.encoder.image_size,
                "has_replay": replay_assets is not None,
                "playback_presets": playback_presets.values(),
            },
        )

    @router.get("/runs")
    async def history(request: Request) -> Response:
        """Return the user's recent runs."""
        return await render_runs(request, access.require_user(request))

    @router.post("/demos/{name}")
    async def run_demo(request: Request, name: str) -> Response:
        """
        Queue a built-in demo.

        Raises:
            HTTPException: If the requested demo is unavailable.
        """
        owner = access.require_write(request)
        preset = playback_presets.get(f"/demos/{name}")
        if preset is None or replay_assets is None:
            raise HTTPException(404, "The demo is unavailable.")
        source = replay_assets.footage()[preset.slug]
        if not source.is_file():
            raise HTTPException(404, "The demo is unavailable.")
        options = ForecastOptions(start=preset.start, steps=preset.steps, seed=preset.seed, compare=True)
        try:
            if name == "ambulance":
                context = await to_thread(
                    prepare_panorama_context,
                    source,
                    queue.encoder,
                    PanoramaSample(),
                    include_policy=bool(settings.policy_path),
                )
                await queue.submit_context(owner, preset.title, context, options)
            else:
                await queue.submit(owner, preset.title, source_chunks(source), options)
        except HTTPException as error:
            return await render_runs(request, owner, message=str(error.detail), status=error.status_code)
        return await render_runs(request, owner, status=202)

    @router.get("/runs/{run_id}")
    async def preview(request: Request, run_id: UUID) -> Response:
        """
        Show the forecast and audio levels.

        Raises:
            HTTPException: If the forecast is unavailable or unreadable.
        """
        owner = access.require_user(request)
        runs = await queue.recent(owner, run_id)
        if not runs or runs[0].status != "complete":
            raise HTTPException(404, "Forecast unavailable.")
        try:
            latents = await to_thread(
                load_latent_preview,
                queue.store.artifact(owner, run_id),
                queue.encoder.video_rate,
            )
        except (
            KeyError,
            OSError,
            SafetensorError,
            TypeCheckError,
            ValueError,
        ) as error:
            raise HTTPException(422, "The forecast could not be displayed.") from error
        return templates.TemplateResponse(request, "latents.html", {"run": runs[0], "latents": latents})

    @router.post("/runs")
    async def create_run(request: Request) -> Response:
        """
        Queue an upload and send back the detected start time.

        Raises:
            HTTPException: If the upload lacks a length, exceeds the limit or contains no usable
                clip.
        """
        account_xid = access.require_write(request)
        try:
            length = request.headers.get("content-length", "")
            if not length.isdecimal():
                raise HTTPException(411, "Upload a clip with a known file size.")
            if int(length) > settings.max_clip_bytes + 64 * 1024:
                raise HTTPException(413, f"Clip exceeds {settings.max_clip_bytes // 1024**2} MiB.")
            async with request.form(max_files=1, max_fields=3) as form:
                clip = form.get("clip")
                if not isinstance(clip, UploadFile) or not clip.filename:
                    raise HTTPException(422, "Choose an audio-video clip.")
                values = {field: form[field] for field in ForecastOptions.model_fields if field in form}
                auto_start = values.get("start") == ""
                if auto_start:
                    del values["start"]
                options = ForecastOptions.model_validate({**values, "compare": True})
                submission = await queue.submit(
                    account_xid,
                    Path(clip.filename).name[:200],
                    upload_chunks(clip),
                    options,
                    auto_start=auto_start,
                )
        except HTTPException as error:
            return await render_runs(
                request,
                account_xid,
                message=str(error.detail),
                status=error.status_code,
            )
        except ValidationError:
            return await render_runs(
                request,
                account_xid,
                message="Check the start time, step count, and seed.",
                status=422,
            )
        response = await render_runs(request, account_xid, status=202)
        if auto_start:
            response.headers["X-SpeakUp-Start"] = str(submission.start)
        return response

    return router


def replay_router(access: DemoSession, templates: Jinja2Templates, assets: ReplayAssets) -> APIRouter:
    """Build the replay routes."""
    router = APIRouter(prefix="/replays")

    @router.get("/ambulance")
    async def page(request: Request) -> Response:
        """Show the camera comparison."""
        access.require_user(request)
        sample, camera_settings = PanoramaSample(), CameraSettings()
        left = camera_settings.action_degrees[0]
        right = camera_settings.action_degrees[-1]
        views = (
            ("opening", f"Opening · {sample.cutoff:.1f} s"),
            ("left", f"Left {abs(left):g}°"),
            ("center", "Hold"),
            ("right", f"Right {right:g}°"),
        )
        footage = assets.footage()
        comparisons = {
            "hut-latent-stream": "Top Hut",
            "ambulance-latent-comparison": "Ambulance",
        }
        return templates.TemplateResponse(
            request,
            "replay.html",
            {
                "views": views,
                "policy_replay": footage["ambulance-policy"].is_file(),
                "comparisons": {name: title for name, title in comparisons.items() if footage[name].is_file()},
                "cutoff": sample.cutoff,
                "replay_time": sample.cutoff + camera_settings.forecast_seconds,
                "field_of_view": camera_settings.field_of_view_degrees,
            },
        )

    @router.get("/footage/{name}")
    async def footage(request: Request, name: str) -> Response:
        """
        Serve a replay clip or still.

        Raises:
            HTTPException: If the requested recording is unavailable.
        """
        access.require_user(request)
        path = assets.footage().get(name)
        if path is None or not path.is_file():
            raise HTTPException(404, "Recorded replay unavailable.")
        return FileResponse(path, media_type="video/mp4" if path.suffix == ".mp4" else "image/webp")

    return router


@jaxtyped(typechecker=beartype)
def project_video_rgb(
    video: Float32[np.ndarray, "step patch feature"],
) -> UInt8[np.ndarray, "step patch 3"]:
    """Map the first three principal components of the clip's patch features to RGB."""
    steps, patches, features = video.shape
    patch_features = video.reshape(steps * patches, features)
    reference_indices = np.random.default_rng(0).choice(
        len(patch_features), min(256, len(patch_features)), replace=False
    )
    reference = patch_features[reference_indices]
    center = reference.mean(axis=0)
    components = np.linalg.svd(reference - center, full_matrices=False).Vh[:3]
    projection = patch_features @ components.T - center @ components.T
    lower, upper = np.percentile(projection, (2, 98), axis=0)
    span = upper - lower
    rgb = np.full((len(patch_features), 3), 0.5)
    np.divide(
        projection - lower,
        span,
        out=rgb[:, : len(span)],
        where=span > np.finfo(np.float32).eps,
    )
    return np.rint(rgb.clip(0, 1) * 255).astype(np.uint8).reshape(steps, patches, 3)


@jaxtyped(typechecker=beartype)
def latent_panel(
    title: str,
    rgb: UInt8[np.ndarray, "step patch 3"],
    action: int | None = None,
    action_source: str | None = None,
    turn_degrees: float | None = None,
) -> LatentPanel:
    """
    Stack frames into a PNG strip.

    @param: title - Caption displayed above the strip. (str)
    @param: rgb - RGB bytes indexed by frame and patch. (np.ndarray)
    @param: action - Optional direction code. (int | None)
    @param: action_source - Label identifying the camera controller. (str | None)
    @param: turn_degrees - Optional signed camera rotation in degrees. (float | None)

    Returns:
        LatentPanel - Encoded image strip with frame count and optional camera metadata.

    Raises:
        ValueError: If the forecast cannot form a valid panel.
    """
    steps, patches = rgb.shape[:2]
    grid_size = isqrt(patches)
    if steps < 1 or grid_size**2 != patches or grid_size < 1 or action not in (None, -1, 0, 1):
        raise ValueError("Invalid forecast panel.")

    preview_size = max(48, grid_size)
    preview = Image.new("RGB", (preview_size, steps * preview_size))
    for step, colors in enumerate(rgb.reshape(steps, grid_size, grid_size, 3)):
        frame = Image.fromarray(colors)
        if preview_size != grid_size:
            frame = frame.resize((preview_size, preview_size), Image.Resampling.BICUBIC)
        preview.paste(frame, (0, step * preview_size))
    with BytesIO() as rendered:
        preview.save(rendered, format="PNG")
        preview_png = b64encode(rendered.getbuffer()).decode("ascii")

    return {
        "title": title,
        "grid_size": grid_size,
        "frame_count": steps,
        "preview_png": preview_png,
        "action": action,
        "action_source": action_source,
        "turn_degrees": turn_degrees,
    }


@jaxtyped(typechecker=beartype)
def summarize_latents(
    panels: list[LatentPanel],
    audio: Float32[np.ndarray, "1 1 step packed_audio_feature"],
    steps_per_second: int,
) -> LatentPreview:
    """
    Compute per-frame RMS values for each audio feature channel.

    These values measure feature magnitude, not sound pressure.

    @param: panels - Video strips for the same forecast. (list[LatentPanel])
    @param: audio - Packed audio features for one sample. (np.ndarray)
    @param: steps_per_second - Playback rate in frames per second. (int)

    Returns:
        LatentPreview - Panels, playback timing and per-channel RMS values.

    Raises:
        ValueError: If frame counts disagree, dimensions are invalid or audio values are nonfinite.
    """
    steps = audio.shape[2]
    audio_features = audio.shape[-1] // 3
    if (
        min(steps, audio_features, steps_per_second) < 1
        or audio.shape[-1] % 3
        or any(panel["frame_count"] != steps for panel in panels)
    ):
        raise ValueError("Invalid latent forecast dimensions.")

    audio_channels = audio.reshape(steps, 3, audio_features)
    # Divide the feature norm by sqrt(width) to get RMS per channel, independent of embedding width.
    audio_levels = np.linalg.norm(audio_channels, axis=-1) / sqrt(audio_features)
    if not np.isfinite(audio_levels).all():
        raise ValueError("Forecast contains non-finite latents.")
    return {
        "panels": panels,
        "steps": steps,
        "steps_per_second": steps_per_second,
        "audio_levels": audio_levels.round(5).tolist(),
        "audio_max": float(audio_levels.max()),
    }


def load_latent_preview(path: Path, video_rate: int) -> LatentPreview:
    """
    Load a saved preview, using the supplied frame rate if the file omits it.

    @param: path - Saved forecast file. (Path)
    @param: video_rate - Fallback playback rate in frames per second. (int)

    Returns:
        LatentPreview - Preview data ready for the HTML player.

    Raises:
        ValueError: If the saved features cannot be displayed.
    """
    with safe_open(str(path), framework="np") as artifact:
        metadata = artifact.metadata() or {}
        tensors = artifact.keys()
        if "stereo_rgb" in tensors:
            views = [
                (mode, title, artifact.get_tensor(f"{mode}_rgb"))
                for mode, title in (
                    (ForecastMode.stereo, "SpeakUp + stereo"),
                    (ForecastMode.muted, "SpeakUp · audio masked"),
                    (ForecastMode.vjepa, "V-JEPA 2.1-B"),
                )
            ]
        else:
            video = artifact.get_tensor("predicted_video")[0, 0]
            if not video.size or not np.isfinite(video).all():
                raise ValueError("Invalid video latents.")
            views = [(ForecastMode.stereo, "Video latents", project_video_rgb(video))]

        panels = []
        for mode, title, rgb in views:
            if mode == ForecastMode.vjepa or f"{mode}_turn_degrees" not in tensors:
                panels.append(latent_panel(title, rgb))
                continue
            panels.append(
                latent_panel(
                    title,
                    rgb,
                    int(artifact.get_tensor(f"{mode}_action").item()),
                    metadata["speakup_action_source"],
                    float(artifact.get_tensor(f"{mode}_turn_degrees").item()),
                )
            )
        return summarize_latents(
            panels,
            artifact.get_tensor("predicted_audio"),
            int(metadata.get("steps_per_second", str(video_rate))),
        )
