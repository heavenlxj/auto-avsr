"""cgpu HTTP service for non-English lip reading (port 8001).

The existing port-8000 service stays untouched: it runs Auto-AVSR in the
``lipread_cgpu`` conda env (torch 2.2.2). MultiVSR/CMLR need torch 2.7.1 and
different Python packages, so they run as a separate systemd unit and conda
env on the same 4090.

API is RunPod-compatible so the backend provider can use the same client:
  POST /run             {"input": {...}, "webhook": "..."} -> {id,status}
  GET  /status/{id}     -> {id,status,output,error,queued_seconds}
  POST /cancel/{id}     -> queued jobs only; in-flight jobs finish
  POST /runsync         -> run inline and return the output
  GET  /health          -> liveness probe

Start:
  LIPREAD_ML_API_TOKEN=xxx PORT=8001 python server.py
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from handler import run_inference

API_TOKEN = (
    os.environ.get("LIPREAD_ML_API_TOKEN")
    or os.environ.get("LIPREAD_API_TOKEN", "")
).strip(" \t\r\n=")
if not API_TOKEN:
    raise SystemExit("LIPREAD_ML_API_TOKEN is required")

# The 4090 is shared with the English service (~8.8GB resident). Keep one
# multilingual job in flight; the semaphore queues the rest and reports
# IN_QUEUE so the backend can fall back to RunPod instead of waiting.
MAX_CONCURRENCY = int(os.environ.get("LIPREAD_ML_MAX_CONCURRENCY", "1"))
SEM = asyncio.Semaphore(MAX_CONCURRENCY)

app = FastAPI(title="lipread-cgpu-multilingual")
JOBS: dict[str, dict] = {}


def _check_auth(request: Request) -> None:
    if request.headers.get("Authorization", "") != f"Bearer {API_TOKEN}":
        raise HTTPException(status_code=401, detail="Unauthorized")


async def _send_webhook(url: str, payload: dict) -> None:
    import aiohttp

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url, json=payload, timeout=aiohttp.ClientTimeout(total=15)
            ) as resp:
                if resp.status != 200:
                    print(f"[cgpu-ml] webhook non-200: {resp.status}", flush=True)
    except Exception as exc:
        print(f"[cgpu-ml] webhook failed: {exc}", flush=True)


async def _run_job(job_id: str, job_input: dict, webhook: str | None) -> None:
    meta = JOBS[job_id].get("meta", {})
    who = (
        f"job={job_id} user={meta.get('user_id', '-')} "
        f"task={meta.get('task_id', '-')} file={meta.get('filename', '-')} "
        f"lang={job_input.get('language', '-')}"
    )
    async with SEM:
        JOBS[job_id]["status"] = "IN_PROGRESS"
        t0 = time.time()
        print(
            f"[cgpu-ml] START {who} dur={meta.get('video_duration')}s "
            f"size={meta.get('file_size')} queue_wait="
            f"{t0 - JOBS[job_id].get('queued_at', t0):.1f}s",
            flush=True,
        )
        try:
            output = await asyncio.to_thread(run_inference, job_input)
            if output.get("error"):
                JOBS[job_id].update(status="FAILED", error=output["error"])
                print(
                    f"[cgpu-ml] DONE {who} status=FAILED "
                    f"elapsed={time.time() - t0:.1f}s err={output['error'][:300]}",
                    flush=True,
                )
            else:
                JOBS[job_id].update(status="COMPLETED", output=output)
                print(
                    f"[cgpu-ml] DONE {who} status=COMPLETED "
                    f"elapsed={time.time() - t0:.1f}s "
                    f"chars={len(output.get('transcript') or '')}",
                    flush=True,
                )
        except Exception as exc:
            import traceback

            traceback.print_exc()
            JOBS[job_id].update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
            print(
                f"[cgpu-ml] DONE {who} status=FAILED "
                f"elapsed={time.time() - t0:.1f}s err={exc}",
                flush=True,
            )
    if webhook:
        await _send_webhook(
            webhook,
            {
                "id": job_id,
                "status": JOBS[job_id]["status"],
                "output": JOBS[job_id].get("output"),
                "error": JOBS[job_id].get("error"),
            },
        )


class RunRequest(BaseModel):
    input: dict = {}
    webhook: str | None = None


@app.get("/health")
async def health():
    return {"status": "ok", "service": "cgpu-multilingual"}


@app.get("/status/probe")
async def probe():
    # Keep the tunnel self-heal probe cheap and auth-free.
    return {"status": "ok"}


@app.post("/run")
async def run(req: RunRequest, request: Request):
    _check_auth(request)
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
    hint = "IN_QUEUE" if SEM.locked() else "IN_PROGRESS"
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
        "meta": meta,
        "language": language,
    }
    print(
        f"[cgpu-ml] SUBMIT job={job_id} user={meta.get('user_id', '-')} "
        f"task={meta.get('task_id', '-')} file={meta.get('filename', '-')} "
        f"dur={meta.get('video_duration')}s size={meta.get('file_size')} "
        f"lang={language} status={hint} url={str(job_input.get('video_url') or job_input.get('url'))[:100]}",
        flush=True,
    )
    asyncio.create_task(_run_job(job_id, job_input, req.webhook))
    return {"id": job_id, "status": hint}


@app.post("/runsync")
async def runsync(req: RunRequest, request: Request):
    _check_auth(request)
    job_input = req.input or {}
    if not (job_input.get("video_url") or job_input.get("url")):
        raise HTTPException(status_code=400, detail="missing video_url")
    job_id = f"ml-{uuid.uuid4().hex[:12]}"
    JOBS[job_id] = {
        "status": "IN_QUEUE",
        "output": None,
        "error": None,
        "queued_at": time.time(),
        "meta": {},
        "language": str(job_input.get("language") or "").strip().lower(),
    }
    await _run_job(job_id, job_input, None)
    job = JOBS[job_id]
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
        return {"id": job_id, "status": "error", "error": "job not found"}
    if job["status"] == "IN_QUEUE":
        job["status"] = "CANCELLED"
        job["error"] = "cancelled (fallback path)"
        print(f"[cgpu-ml] CANCEL job={job_id} (queued job freed)", flush=True)
        return {"id": job_id, "status": "CANCELLED"}
    return {
        "id": job_id,
        "status": job["status"],
        "note": "in-flight, cannot cancel",
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8001"))
    # cgpu exposes this through the reverse SSH tunnel only; do not bind the
    # public interface. Override only for an explicit local test.
    host = os.environ.get("LIPREAD_ML_BIND_HOST", "127.0.0.1")
    uvicorn.run(app, host=host, port=port)
