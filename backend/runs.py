from asyncio import Lock, to_thread
from collections.abc import AsyncIterable
from datetime import UTC, datetime
from logging import getLogger
from pathlib import Path
from uuid import UUID, uuid4
import duckdb
from fastapi import HTTPException
from pydantic import SecretStr
from safetensors import safe_open
from backend.schema import (
    DeploymentSettings,
    ForecastOptions,
    ForecastRun,
    ForecastSubmission,
    ForecastWorker,
    ReplayAssets,
    ReplayDecision,
    ReplayMode,
    ReplayStatus,
    ReplayWorker,
)
from configs.schema import EncoderConfig


class RunStore:
    def __init__(self, directory: Path) -> None:
        self.database = directory / "runs.duckdb"
        self.artifacts = directory / "runs"

    def initialize(self, accounts: dict[str, SecretStr]) -> frozenset[UUID]:
        self.artifacts.mkdir(parents=True, exist_ok=True)
        with duckdb.connect(self.database) as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    account_xid UUID PRIMARY KEY,
                    username VARCHAR NOT NULL UNIQUE,
                    password_hash VARCHAR
                )
                """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS registered_users (
                    account_xid UUID PRIMARY KEY REFERENCES users(account_xid)
                )
                """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id UUID PRIMARY KEY,
                    owner UUID NOT NULL REFERENCES users(account_xid),
                    filename VARCHAR NOT NULL,
                    created_at TIMESTAMP NOT NULL,
                    model VARCHAR NOT NULL,
                    start_seconds DOUBLE NOT NULL,
                    euler_steps INTEGER NOT NULL,
                    seed BIGINT NOT NULL,
                    status VARCHAR NOT NULL,
                    call_id VARCHAR NOT NULL
                )
                """)
            connection.begin()
            connection.execute("""
                UPDATE users SET password_hash = NULL
                WHERE account_xid NOT IN (SELECT account_xid FROM registered_users)
                """)
            if accounts:
                connection.executemany(
                    """
                    INSERT INTO users (account_xid, username, password_hash)
                    SELECT ?, ?, ?
                    WHERE NOT EXISTS (
                        SELECT 1 FROM registered_users JOIN users USING (account_xid)
                        WHERE users.username = ?
                    )
                    ON CONFLICT (username) DO UPDATE SET password_hash = excluded.password_hash
                    """,
                    [
                        (uuid4(), username, password_hash.get_secret_value(), username)
                        for username, password_hash in accounts.items()
                    ],
                )
            connection.commit()
            rows = connection.execute(
                "SELECT account_xid FROM users WHERE password_hash IS NOT NULL"
            ).fetchall()
        return frozenset(account_xid for (account_xid,) in rows)

    def register(self, username: str, password_hash: str) -> UUID | None:
        with duckdb.connect(self.database) as connection:
            connection.begin()
            row = connection.execute(
                """
                INSERT INTO users (account_xid, username, password_hash)
                VALUES (?, ?, ?)
                ON CONFLICT (username) DO NOTHING
                RETURNING account_xid
                """,
                [uuid4(), username, password_hash],
            ).fetchone()
            if row is not None:
                connection.execute("INSERT INTO registered_users VALUES (?)", [row[0]])
            connection.commit()
        return row[0] if row is not None else None

    def credentials(self, username: str | None) -> tuple[UUID, str] | None:
        with duckdb.connect(self.database) as connection:
            return connection.execute(
                "SELECT account_xid, password_hash FROM users WHERE username = ? AND password_hash IS NOT NULL",
                [username],
            ).fetchone()

    def artifact(self, owner: UUID, run_id: UUID) -> Path:
        return self.artifacts / str(owner) / f"{run_id}.safetensors"

    def enqueue(
        self,
        run_id: UUID,
        owner: UUID,
        filename: str,
        model: str,
        options: ForecastOptions,
        call_id: str,
    ) -> None:
        timestamp = datetime.now(UTC).replace(tzinfo=None)
        with duckdb.connect(self.database) as connection:
            connection.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?)",
                [
                    run_id,
                    owner,
                    filename,
                    timestamp,
                    model,
                    options.start,
                    options.steps,
                    options.seed,
                    call_id,
                ],
            )

    def finish(self, owner: UUID, run_id: UUID, result: bytes | None) -> None:
        if result is None:
            with duckdb.connect(self.database) as connection:
                connection.execute(
                    "UPDATE runs SET status = 'failed' WHERE owner = ? AND run_id = ?",
                    [owner, run_id],
                )
            return
        path = self.artifact(owner, run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_suffix(".tmp")
        try:
            staging.write_bytes(result)
            staging.replace(path)
            with duckdb.connect(self.database) as connection:
                connection.execute(
                    "UPDATE runs SET status = 'complete' WHERE owner = ? AND run_id = ?",
                    [owner, run_id],
                )
        except Exception:
            staging.unlink(missing_ok=True)
            path.unlink(missing_ok=True)
            raise

    def recent(self, owner: UUID, run_id: UUID | None = None) -> list[ForecastRun]:
        with duckdb.connect(self.database) as connection:
            rows = connection.execute(
                """
                SELECT run_id, filename, created_at, model, start_seconds, euler_steps, seed, status, call_id
                FROM runs WHERE owner = ? AND (? IS NULL OR run_id = ?) ORDER BY created_at DESC LIMIT 12
                """,
                [owner, run_id, run_id],
            ).fetchall()
        return [
            ForecastRun(
                run_id=run_id,
                filename=filename,
                created_at=created_at,
                model=model,
                options=ForecastOptions(start=start, steps=steps, seed=seed),
                status=status,
                call_id=call_id,
            )
            for run_id, filename, created_at, model, start, steps, seed, status, call_id in rows
        ]


class ForecastQueue:
    def __init__(
        self,
        settings: DeploymentSettings,
        encoder: EncoderConfig,
        store: RunStore,
        worker: ForecastWorker,
    ) -> None:
        self.settings = settings
        self.encoder = encoder
        self.store = store
        self.worker = worker
        self.state = Lock()

    async def submit(
        self,
        owner: UUID,
        filename: str,
        chunks: AsyncIterable[bytes],
        options: ForecastOptions,
        *,
        auto_start: bool = False,
    ) -> ForecastSubmission:
        clip = bytearray()
        async for chunk in chunks:
            if len(clip) + len(chunk) > self.settings.max_clip_bytes:
                raise HTTPException(
                    413, f"Clip exceeds {self.settings.max_clip_bytes // 1024**2} MiB."
                )
            clip.extend(chunk)
        if not clip:
            raise HTTPException(422, "Upload an audio-video clip.")
        start = None if auto_start else options.start
        prepared = await self.worker.prepare(bytes(clip), start, self.encoder)
        if isinstance(prepared, str):
            raise HTTPException(422, prepared)
        context, resolved_start = prepared
        resolved_options = options.model_copy(update={"start": resolved_start})
        run_id = await self.submit_context(owner, filename, context, resolved_options)
        return ForecastSubmission(run_id, resolved_start)

    async def submit_context(
        self, owner: UUID, filename: str, context: bytes, options: ForecastOptions
    ) -> UUID:
        async with self.state:
            runs = await self.refresh(owner)
            if any(run.status == "queued" for run in runs):
                raise HTTPException(429, "Wait for your current forecast to finish.")
            run_id = uuid4()
            call_id = await self.worker.submit(context, options)
            try:
                await to_thread(
                    self.store.enqueue,
                    run_id,
                    owner,
                    filename,
                    self.settings.model_path,
                    options,
                    call_id,
                )
            except Exception:
                await self.worker.cancel(call_id)
                raise
            await self.worker.commit()
            return run_id

    async def refresh(
        self, owner: UUID, run_id: UUID | None = None
    ) -> list[ForecastRun]:
        runs = await to_thread(self.store.recent, owner, run_id)
        changed = False
        for run in runs:
            if run.status != "queued":
                continue
            try:
                payload = await self.worker.result(run.call_id)
            except Exception:
                getLogger(__name__).exception("Forecast job %s failed", run.run_id)
                await to_thread(self.store.finish, owner, run.run_id, None)
            else:
                if payload is None:
                    continue
                await to_thread(self.store.finish, owner, run.run_id, payload)
            changed = True
        if changed:
            await self.worker.commit()
            return await to_thread(self.store.recent, owner, run_id)
        return runs

    async def recent(
        self, owner: UUID, run_id: UUID | None = None
    ) -> list[ForecastRun]:
        async with self.state:
            return await self.refresh(owner, run_id)


def read_replay(path: Path) -> ReplayStatus:
    with safe_open(str(path), framework="np") as data:
        candidates = tuple(data.get_slice("candidate_latents").get_shape())
        yaws = data.get_tensor("yaw_degrees")
        logits = data.get_tensor("logits")
    modes = tuple(ReplayMode)
    if (
        candidates != (1, 3, 256, 768)
        or yaws.shape != (1, len(modes))
        or logits.shape != (1, len(modes), 3)
    ):
        raise ValueError("Invalid ambulance replay output.")
    return ReplayStatus(
        state="complete",
        candidate_shape=candidates,
        decisions=tuple(
            ReplayDecision(
                mode=mode, yaw=yaws[0, index], logits=logits[0, index].tolist()
            )
            for index, mode in enumerate(modes)
        ),
    )


class AmbulanceReplay:
    def __init__(
        self, assets: ReplayAssets, data_path: Path, worker: ReplayWorker
    ) -> None:
        self.assets, self.worker = assets, worker
        self.result_path = data_path / "replays" / "ambulance.safetensors"
        self.pending_path = self.result_path.with_suffix(".call")
        self.lock = Lock()

    async def resolve(self) -> ReplayStatus:
        if not self.pending_path.is_file():
            if self.result_path.is_file():
                return await to_thread(read_replay, self.result_path)
            return ReplayStatus(state="ready")
        call_id = await to_thread(self.pending_path.read_text)
        try:
            result = await self.worker.result(call_id)
            if result is None:
                return ReplayStatus(state="pending")
            staging = self.result_path.with_suffix(".tmp")
            await to_thread(staging.write_bytes, result)
            try:
                summary = await to_thread(read_replay, staging)
                await to_thread(staging.replace, self.result_path)
            finally:
                await to_thread(staging.unlink, missing_ok=True)
        except Exception:
            getLogger(__name__).exception("The ambulance replay failed.")
            summary = ReplayStatus(state="failed")
        await to_thread(self.pending_path.unlink, missing_ok=True)
        await self.worker.commit()
        return summary

    async def status(self) -> ReplayStatus:
        async with self.lock:
            return await self.resolve()

    async def start(self) -> ReplayStatus:
        async with self.lock:
            status = await self.resolve()
            if status.state == "pending":
                return status
            context = await self.worker.prepare_replay(
                self.assets.footage()["ambulance-demo"]
            )
            self.pending_path.parent.mkdir(parents=True, exist_ok=True)
            call_id = await self.worker.submit_replay(context)
            try:
                await to_thread(self.pending_path.write_text, call_id)
                await to_thread(self.result_path.unlink, missing_ok=True)
            except OSError:
                await self.worker.cancel(call_id)
                await to_thread(self.pending_path.unlink, missing_ok=True)
                raise
            await self.worker.commit()
            return ReplayStatus(state="pending")
