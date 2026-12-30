"""HTTP service for non-English lip reading (MultiVSR/CMLR, port 8001).

The English Auto-AVSR service is separate (port 8000 on cgpu). MultiVSR/CMLR
need torch 2.7.1 and different Python packages, so they run as a separate
systemd unit / RunPod-compatible HTTP server on gpu54 (primary) and as a local
rollback instance on cgpu.

API is RunPod-compatible so the backend provider can use the same client:
  POST /run             {"input": {...}, "webhook": "..."} -> {id,status}
  GET  /status/{id}     -> {id,status,output,error,queued_seconds}
  POST /cancel/{id}     -> queued jobs only; in-flight jobs finish
  POST /runsync         -> run inline and return the output
  GET  /health          -> liveness probe (gpu_free_mb + queue telemetry)

Webhook delivery is retried with exponential backoff because a single timed-out
callback used to leave the backend task stuck in ``processing``.

Start:
  LIPREAD_ML_API_TOKEN=xxx PORT=8001 python server.py
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
import traceback
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from handler import WORKER_VERSION, run_inference

_svc = (os.environ.get("LIPREAD_ML_SERVICE_NAME") or "multilingual").strip()
SERVICE_NAME = _svc or "multilingual"
LOG_TAG = f"[{SERVICE_NAME}]"

API_TOKEN = (
    os.environ.get("LIPREAD_ML_API_TOKEN")
    or os.environ.get("LIPREAD_API_TOKEN", "")
).strip(" \t\r\n=")
if not API_TOKEN:
    raise SystemExit("LIPREAD_ML_API_TOKEN is required")


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(os.environ.get(name, str(default))))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    try:
        return max(minimum, float(os.environ.get(name, str(default))))
    except (TypeError, ValueError):
        return default


# The 4090 is shared with the English service on cgpu (~8.8GB resident) and
# dedicated on gpu54. Keep one multilingual job in flight by default; the
# semaphore queues the rest and reports IN_QUEUE so the backend can fall back
# to RunPod instead of waiting.
MAX_CONCURRENCY = _env_int("LIPREAD_ML_MAX_CONCURRENCY", 1)
SEM = asyncio.Semaphore(MAX_CONCURRENCY)

WEBHOOK_TIMEOUT_S = _env_float("LIPREAD_ML_WEBHOOK_TIMEOUT_S", 15.0, 1.0)
WEBHOOK_MAX_ATTEMPTS = _env_int("LIPREAD_ML_WEBHOOK_MAX_ATTEMPTS", 3)
WEBHOOK_BACKOFF_S = _env_float("LIPREAD_ML_WEBHOOK_BACKOFF_S", 2.0, 0.0)

# Keep terminal jobs long enough for the backend's stale-task poller to read
# the result, while bounding the in-memory JOBS dict.
JOB_RETENTION_S = _env_float("LIPREAD_ML_JOB_RETENTION_S", 6 * 3600.0, 60.0)
_GPU_CACHE_TTL_S = 5.0

ACTIVE_STATUSES = ("IN_QUEUE", "IN_PROGRESS")
TERMINAL_STATUSES = ("COMPLETED", "FAILED", "CANCELLED", "CANCELED")

app = FastAPI(title="lipread-multilingual")
JOBS: dict[str, dict] = {}

_gpu_probe_at = 0.0
_gpu_free_cache: int | None = None
_last_health_snapshot: tuple | None = None


def _active_jobs_summary() -> str:
    """Compact snapshot of jobs currently holding/awaiting the GPU."""
    now = time.time()
    parts: list[str] = []
    for jid, job in JOBS.items():
        status = job.get("status")
        if status not in ACTIVE_STATUSES:
            continue
        meta = job.get("meta") or {}
        started = job.get("started_at") or job.get("queued_at") or now
        parts.append(
            f"{jid}:{status}:lang={job.get('language') or '-'}:"
            f"task={meta.get('task_id') or '-'}:age={now - started:.1f}s"
        )
    return ",".join(parts) or "-"


def _job_brief(job_id: str, job: dict) -> str:
    meta = job.get("meta") or {}
    return (
        f"job={job_id} status={job.get('status') or '-'} "
        f"user={meta.get('user_id') or '-'} task={meta.get('task_id') or '-'} "
        f"file={meta.get('filename') or '-'} lang={job.get('language') or '-'}"
    )


def _check_auth(request: Request) -> None:
    if request.headers.get("Authorization", "") != f"Bearer {API_TOKEN}":
        raise HTTPException(status_code=401, detail="Unauthorized")


def _probe_gpu_free_mb() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip().splitlines()
        if out:
            return int(out[0].strip())
    except Exception:
        pass
    return None


def _gpu_free_mb() -> int | None:
    """Cached nvidia-smi probe: backend calls /health before every submit."""
    global _gpu_probe_at, _gpu_free_cache
    now = time.monotonic()
    if _gpu_probe_at and now - _gpu_probe_at < _GPU_CACHE_TTL_S:
        return _gpu_free_cache
    _gpu_free_cache = _probe_gpu_free_mb()
    _gpu_probe_at = now
    return _gpu_free_cache


def _active_job_count() -> int:
    return sum(1 for job in JOBS.values() if job.get("status") in ACTIVE_STATUSES)


def _next_queue_status() -> str:
    """Decide admission synchronously, before the background task starts.

    Counting existing active jobs (instead of checking ``SEM.locked()``) closes
    the race where two simultaneous /run requests could both be told
    IN_PROGRESS before either task acquired the semaphore.
    """
    return "IN_QUEUE" if _active_job_count() >= MAX_CONCURRENCY else "IN_PROGRESS"


def _prune_jobs(now: float | None = None) -> int:
    now = time.time() if now is None else now
    cutoff = now - JOB_RETENTION_S
    stale = []
    for job_id, job in JOBS.items():
        if job.get("status") not in TERMINAL_STATUSES:
            continue
        finished = job.get("finished_at")
        if finished is None:
            finished = job.get("queued_at", 0)
        if finished < cutoff:
            stale.append(job_id)
    for job_id in stale:
        JOBS.pop(job_id, None)
    if stale:
        print(f"{LOG_TAG} pruned {len(stale)} old job(s)", flush=True)
    return len(stale)


def _redact_url(url: str) -> str:
    return url.split("?", 1)[0][:140]


async def _send_webhook(url: str, payload: dict, job_id: str | None = None) -> bool:
    """POST the result with retries; returns True when the backend got 2xx."""
    import aiohttp

    label = job_id or str(payload.get("id") or "?")
    timeout = aiohttp.ClientTimeout(total=WEBHOOK_TIMEOUT_S)
    async with aiohttp.ClientSession() as session:
        for attempt in range(1, WEBHOOK_MAX_ATTEMPTS + 1):
            retryable = True
            try:
                async with session.post(url, json=payload, timeout=timeout) as resp:
                    if 200 <= resp.status < 300:
                        if attempt > 1:
                            print(
                                f"{LOG_TAG} webhook delivered job={label} "
                                f"attempt={attempt}/{WEBHOOK_MAX_ATTEMPTS}",
                                flush=True,
                            )
                        return True
                    body = ""
                    try:
                        body = (await resp.text())[:200]
                    except Exception:
                        pass
                    detail = f"HTTP {resp.status} body={body!r}"
                    retryable = resp.status in (408, 425, 429) or resp.status >= 500
            except Exception as exc:
                # TimeoutError has an empty str(); include the class name.
                detail = f"{type(exc).__name__}: {exc!r}"
                retryable = True

            if attempt >= WEBHOOK_MAX_ATTEMPTS or not retryable:
                print(
                    f"{LOG_TAG} webhook failed job={label} "
                    f"attempt={attempt}/{WEBHOOK_MAX_ATTEMPTS} "
                    f"url={_redact_url(url)} error={detail}",
                    flush=True,
                )
                return False

            delay = WEBHOOK_BACKOFF_S * (2 ** (attempt - 1))
            print(
                f"{LOG_TAG} webhook retry job={label} "
                f"attempt={attempt}/{WEBHOOK_MAX_ATTEMPTS} in {delay:.1f}s "
                f"error={detail}",
                flush=True,
            )
            await asyncio.sleep(delay)
    return False


async def _run_job(job_id: str, job_input: dict, webhook: str | None) -> None:
    async with SEM:
        job = JOBS.get(job_id)
        if job is None:
            return
        if job.get("status") == "CANCELLED":
            print(
                f"{LOG_TAG} SKIP cancelled job={job_id} (never acquired GPU)",
                flush=True,
            )
            return
        meta = job.get("meta", {})
        queued_at = job.get("queued_at", time.time())
        job["status"] = "IN_PROGRESS"
        job["started_at"] = time.time()
        t0 = time.time()
        queue_wait = t0 - queued_at
        who = (
            f"job={job_id} user={meta.get('user_id', '-')} "
            f"task={meta.get('task_id', '-')} file={meta.get('filename', '-')} "
            f"lang={job_input.get('language', '-')}"
        )
        print(
            f"{LOG_TAG} START {who} dur={meta.get('video_duration')}s "
            f"size={meta.get('file_size')} queue_wait={queue_wait:.1f}s "
            f"gpu_free_mb={_gpu_free_mb()} "
            f"active={_active_job_count()}/{MAX_CONCURRENCY} "
            f"active_jobs=[{_active_jobs_summary()}]",
            flush=True,
        )
        try:
            output = await asyncio.to_thread(run_inference, job_input)
            elapsed = time.time() - t0
            if output.get("error"):
                job.update(status="FAILED", error=output["error"])
                print(
                    f"{LOG_TAG} DONE {who} status=FAILED "
                    f"elapsed={elapsed:.1f}s queue_wait={queue_wait:.1f}s "
                    f"model={output.get('model', '-')} "
                    f"err={output['error'][:300]}",
                    flush=True,
                )
            else:
                job.update(status="COMPLETED", output=output)
                print(
                    f"{LOG_TAG} DONE {who} status=COMPLETED "
                    f"elapsed={elapsed:.1f}s queue_wait={queue_wait:.1f}s "
                    f"model={output.get('model', '-')} "
                    f"chars={len(output.get('transcript') or '')} "
                    f"segments={len(output.get('segments') or [])}",
                    flush=True,
                )
        except Exception as exc:
            job.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
            print(
                f"{LOG_TAG} DONE {who} status=FAILED "
                f"elapsed={time.time() - t0:.1f}s queue_wait={queue_wait:.1f}s "
                f"err={type(exc).__name__}: {exc}",
                flush=True,
            )
            traceback.print_exc()
        finally:
            job["finished_at"] = time.time()
    if webhook:
        await _send_webhook(
            webhook,
            {
                "id": job_id,
                "status": job["status"],
                "output": job.get("output"),
                "error": job.get("error"),
            },
            job_id=job_id,
        )


def _log_task_error(task: asyncio.Task) -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        print(f"{LOG_TAG} background job crashed: {type(exc).__name__}: {exc}", flush=True)


class RunRequest(BaseModel):
    input: dict = {}
    webhook: str | None = None


@app.get("/health")
async def health():
    global _last_health_snapshot
    statuses = [job.get("status") for job in JOBS.values()]
    gpu_free = _gpu_free_mb()
    in_progress = sum(1 for s in statuses if s == "IN_PROGRESS")
    queued = sum(1 for s in statuses if s == "IN_QUEUE")
    snapshot = (in_progress, queued, gpu_free)
    if snapshot != _last_health_snapshot:
        _last_health_snapshot = snapshot
        print(
            f"{LOG_TAG} HEALTH status=ok in_progress={in_progress} queued={queued} "
            f"max_concurrency={MAX_CONCURRENCY} gpu_free_mb={gpu_free} "
            f"active_jobs=[{_active_jobs_summary()}]",
            flush=True,
        )
    return {
        "status": "ok",
        "service": SERVICE_NAME,
        "version": WORKER_VERSION,
        "gpu_free_mb": gpu_free,
        "max_concurrency": MAX_CONCURRENCY,
        "in_progress": in_progress,
        "queued": queued,
    }


@app.get("/status/probe")
async def probe():
    # Keep the tunnel self-heal probe cheap and auth-free.
    return {"status": "ok"}


@app.post("/run")
async def run(req: RunRequest, request: Request):
    _check_auth(request)
    _prune_jobs()
    job_input = req.input or {}
    if not (job_input.get("video_url") or job_input.get("url")):
        raise HTTPException(status_code=400, detail="missing video_url")
    language = str(job_input.get("language") or "").strip().lower()
    if language == "en":
        raise HTTPException(
            status_code=400,
            detail="English is served by the Auto-AVSR service on port 8000",
        )

    job_id = f"ml-{uuid.uuid4().hex[:12]}"
    active_before = _active_job_count()
    queued_before = sum(1 for job in JOBS.values() if job.get("status") == "IN_QUEUE")
    active_summary = _active_jobs_summary()
    hint = _next_queue_status()
    gpu_free = _gpu_free_mb()
    meta = {
        "user_id": job_input.get("user_id"),
        "task_id": job_input.get("task_id"),
        "filename": job_input.get("filename"),
        "video_duration": job_input.get("video_duration"),
        "file_size": job_input.get("file_size"),
    }
    JOBS[job_id] = {
        "status": hint,
        "output": None,
        "error": None,
        "queued_at": time.time(),
        "finished_at": None,
        "meta": meta,
        "language": language,
    }
    raw_url = str(job_input.get("video_url") or job_input.get("url") or "")
    remote = request.client.host if request.client else "-"
    print(
        f"{LOG_TAG} SUBMIT job={job_id} user={meta.get('user_id', '-')} "
        f"task={meta.get('task_id', '-')} file={meta.get('filename', '-')} "
        f"dur={meta.get('video_duration')}s size={meta.get('file_size')} "
        f"lang={language} status={hint} "
        f"active={active_before}/{MAX_CONCURRENCY} queued={queued_before} "
        f"gpu_free_mb={gpu_free} remote={remote} "
        f"webhook={'yes' if req.webhook else 'no'} url={_redact_url(raw_url)}",
        flush=True,
    )
    if hint == "IN_QUEUE":
        print(
            f"{LOG_TAG} QUEUED job={job_id} reason=concurrency "
            f"active_jobs=[{active_summary}]",
            flush=True,
        )
    task = asyncio.create_task(_run_job(job_id, job_input, req.webhook))
    task.add_done_callback(_log_task_error)
    return {"id": job_id, "status": hint}


@app.post("/runsync")
async def runsync(req: RunRequest, request: Request):
    _check_auth(request)
    _prune_jobs()
    job_input = req.input or {}
    if not (job_input.get("video_url") or job_input.get("url")):
        raise HTTPException(status_code=400, detail="missing video_url")
    job_id = f"ml-{uuid.uuid4().hex[:12]}"
    JOBS[job_id] = {
        "status": "IN_QUEUE",
        "output": None,
        "error": None,
        "queued_at": time.time(),
        "finished_at": None,
        "meta": {},
        "language": str(job_input.get("language") or "").strip().lower(),
    }
    await _run_job(job_id, job_input, None)
    job = JOBS.get(job_id, {"status": "FAILED", "error": "job vanished"})
    return {
        "id": job_id,
        "status": job["status"],
        "output": job["output"],
        "error": job["error"],
    }


@app.get("/status/{job_id}")
async def status(job_id: str, request: Request):
    _check_auth(request)
    job = JOBS.get(job_id)
    if not job:
        return {"id": job_id, "status": "error", "error": "job not found"}
    resp = {
        "id": job_id,
        "status": job["status"],
        "output": job["output"],
        "error": job["error"],
        "language": job.get("language"),
    }
    if job.get("queued_at") is not None:
        resp["queued_seconds"] = int(time.time() - job["queued_at"])
    return resp


@app.post("/cancel/{job_id}")
async def cancel(job_id: str, request: Request):
    _check_auth(request)
    job = JOBS.get(job_id)
    if not job:
        print(f"{LOG_TAG} CANCEL_MISS job={job_id} (not found)", flush=True)
        return {"id": job_id, "status": "error", "error": "job not found"}
    if job["status"] == "IN_QUEUE":
        waited = time.time() - (job.get("queued_at") or time.time())
        job["status"] = "CANCELLED"
        job["error"] = "cancelled (fallback path)"
        job["finished_at"] = time.time()
        print(
            f"{LOG_TAG} CANCEL {_job_brief(job_id, job)} "
            f"queue_wait={waited:.1f}s active_jobs=[{_active_jobs_summary()}] "
            f"(queued job freed)",
            flush=True,
        )
        return {"id": job_id, "status": "CANCELLED"}
    print(
        f"{LOG_TAG} CANCEL_IGNORED {_job_brief(job_id, job)} "
        f"(in-flight, cannot cancel)",
        flush=True,
    )
    return {
        "id": job_id,
        "status": job["status"],
        "note": "in-flight, cannot cancel",
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8001"))
    # Lookup is through the reverse SSH tunnel only; do not bind the public
    # interface. Override only for an explicit local test.
    host = os.environ.get("LIPREAD_ML_BIND_HOST", "127.0.0.1")
    print(
        f"{LOG_TAG} STARTING version={WORKER_VERSION} port={port} host={host} "
        f"max_concurrency={MAX_CONCURRENCY} "
        f"gpu_free_mb={_gpu_free_mb()} "
        f"webhook_timeout={WEBHOOK_TIMEOUT_S}s webhook_attempts={WEBHOOK_MAX_ATTEMPTS} "
        f"job_retention={JOB_RETENTION_S:.0f}s",
        flush=True,
    )
    uvicorn.run(app, host=host, port=port)
