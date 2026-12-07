"""
Authenticated lip-reading inference service (bgpu).

Replaces the runpod SDK local API server with a FastAPI app that:
  - requires `Authorization: Bearer <LIPREAD_API_TOKEN>` on every request
  - exposes RunPod-compatible endpoints: POST /run, GET /status/{id}, POST /runsync
  - POSTs the RunPod-style webhook payload on completion (if `webhook` given)
  - loads the Auto-AVSR model once at startup (reuses handler.READER)

Start:
  LIPREAD_API_TOKEN=xxx uvicorn server:app --host 0.0.0.0 --port 8000
"""
import asyncio
import base64
import os
import sys
import tempfile
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "engine"))

import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from pydantic import BaseModel  # noqa: E402

# Defensive: env values sometimes carry trailing junk (e.g. "token=\n" from a
# bad export). HTTP headers cannot carry CR/LF, so strip them here or the
# service locks out every client. See docs/gpu-inference-concurrency.md.
API_TOKEN = os.environ.get("LIPREAD_API_TOKEN", "").strip(" \t\r\n=")
if not API_TOKEN:
    raise SystemExit("LIPREAD_API_TOKEN is required")

# Concurrency guard: the GPU has ~3GB free VRAM and fp32 inference peaks at
# ~2.2GB, so only 1 task may run at a time. Excess requests queue (FIFO) and
# stay IN_QUEUE until a slot frees up. Tune via LIPREAD_MAX_CONCURRENCY.
MAX_CONCURRENCY = int(os.environ.get("LIPREAD_MAX_CONCURRENCY", "1"))
SEM = asyncio.Semaphore(MAX_CONCURRENCY)

# Load model once at startup (prints progress, reuses handler module-level READER)
from handler import READER  # noqa: E402
from pipeline import release_gpu_cache  # noqa: E402

app = FastAPI(title="lipread-bgpu")
JOBS: dict[str, dict] = {}  # job_id -> {status, output, error, created, backend}


def _check_auth(request: Request) -> None:
    auth = request.headers.get("Authorization", "")
    if auth != f"Bearer {API_TOKEN}":
        raise HTTPException(status_code=401, detail="Unauthorized")


def _download_video(video_url: str) -> str:
    """Download to a temp file; returns the temp path."""
    tmp = tempfile.mktemp(suffix=".mp4")
    if video_url.startswith("data:"):
        b64 = video_url.split(",", 1)[1]
        with open(tmp, "wb") as f:
            f.write(base64.b64decode(b64))
    else:
        import shutil
        import urllib.request
        from urllib.parse import quote

        # Cloudflare behind storage.lipread.pro returns 403 for requests with
        # NO User-Agent header — always send one. URL-encode non-ASCII chars
        # (Unicode filenames crash urllib's ascii request-line encoding).
        safe = ":/%#?&=@[]!$'()*+,;~.-_"
        encoded_url = quote(video_url, safe=safe)
        req = urllib.request.Request(
            encoded_url, headers={"User-Agent": "lipread-worker/1.0"}
        )
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
    return tmp


def _transcribe(video_url: str, hflip: bool, max_seconds: int, nbest: int) -> dict:
    """Download + transcribe. Returns the worker output dict."""
    tmp = _download_video(video_url)
    try:
        out = READER.transcribe(tmp, nbest=nbest, hflip=hflip, max_seconds=max_seconds)
        segments = []
        for r in out.get("segments", []):
            if not r.get("text"):
                continue
            a, b = r["seg_time"]
            segments.append({
                "text": r["text"],
                "start": round(a, 2),
                "end": round(b, 2),
                "score": round(r["nbest"][0]["score"], 3) if r.get("nbest") else None,
                "nbest": [
                    {"text": h["text"], "score": round(h["score"], 3)}
                    for h in r.get("nbest", [])
                ],
            })
        return {
            "transcript": (out.get("transcript") or "").strip(),
            "segments": segments,
            "n_segments": out.get("n_segments", len(segments)),
            "no_face": bool(out.get("no_face", False)),
            "hflip": hflip,
            "detector": os.environ.get("LIPREAD_DETECTOR", "mediapipe"),
            "device": "cuda" if _cuda_available() else "cpu",
        }
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
        release_gpu_cache()


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


async def _send_webhook(url: str, payload: dict) -> None:
    import aiohttp

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status != 200:
                    print(f"[webhook] non-200: {resp.status}", flush=True)
    except Exception as e:
        print(f"[webhook] failed: {e}", flush=True)


async def _run_job(job_id: str, video_url: str, opts: dict, webhook: str | None) -> None:
    # Wait for a concurrency slot (queues FIFO beyond MAX_CONCURRENCY).
    # Job stays IN_QUEUE while waiting — clients can read queued_seconds.
    meta = JOBS[job_id].get("meta", {})
    who = (f"job={job_id} user={meta.get('user_id', '-')} "
           f"task={meta.get('task_id', '-')} file={meta.get('filename', '-')}")
    async with SEM:
        JOBS[job_id]["status"] = "IN_PROGRESS"
        t0 = time.time()
        print(f"[bgpu] START {who} dur={meta.get('video_duration')}s "
              f"size={meta.get('file_size')} queue_wait={t0 - JOBS[job_id].get('queued_at', t0):.1f}s",
              flush=True)
        try:
            output = await asyncio.to_thread(
                _transcribe,
                video_url,
                bool(opts.get("hflip", False)),
                int(opts.get("max_seconds", 60)),
                int(opts.get("nbest", 5)),
            )
            JOBS[job_id].update(status="COMPLETED", output=output)
            print(f"[bgpu] DONE {who} status=COMPLETED elapsed={time.time()-t0:.1f}s "
                  f"({output['n_segments']} segs, {len(output['transcript'])} chars)", flush=True)
        except Exception as e:
            import traceback

            traceback.print_exc()
            JOBS[job_id].update(status="FAILED", error=str(e))
            print(f"[bgpu] DONE {who} status=FAILED elapsed={time.time()-t0:.1f}s err={e}", flush=True)
    if webhook:
        await _send_webhook(webhook, {
            "id": job_id,
            "status": JOBS[job_id]["status"],
            "output": JOBS[job_id].get("output"),
            "error": JOBS[job_id].get("error"),
        })


class RunRequest(BaseModel):
    input: dict = {}
    webhook: str | None = None


@app.post("/run")
async def run(req: RunRequest, request: Request):
    _check_auth(request)
    video_url = (req.input or {}).get("video_url")
    if not video_url:
        raise HTTPException(status_code=400, detail="missing video_url")
    job_id = f"job-{uuid.uuid4().hex[:12]}"
    # Report the real concurrency state at submit time: if the semaphore is
    # free, the job starts immediately (IN_PROGRESS); if busy, it queues
    # (IN_QUEUE). Callers use this to decide whether to fall back — a
    # transient IN_QUEUE (task not yet scheduled) would cause false fallbacks.
    hint = "IN_QUEUE" if SEM.locked() else "IN_PROGRESS"
    meta = {
        "user_id": (req.input or {}).get("user_id"),
        "task_id": (req.input or {}).get("task_id"),
        "filename": (req.input or {}).get("filename"),
        "video_duration": (req.input or {}).get("video_duration"),
        "file_size": (req.input or {}).get("file_size"),
    }
    JOBS[job_id] = {
        "status": hint, "output": None, "error": None,
        "queued_at": time.time(), "meta": meta,
    }
    print(
        f"[bgpu] SUBMIT job={job_id} user={meta.get('user_id', '-')} "
        f"task={meta.get('task_id', '-')} file={meta.get('filename', '-')} "
        f"dur={meta.get('video_duration')}s size={meta.get('file_size')} "
        f"status={hint} url={video_url[:100]}",
        flush=True,
    )
    asyncio.create_task(_run_job(job_id, video_url, req.input or {}, req.webhook))
    return {"id": job_id, "status": hint}


@app.post("/runsync")
async def runsync(req: RunRequest, request: Request):
    _check_auth(request)
    video_url = (req.input or {}).get("video_url")
    if not video_url:
        raise HTTPException(status_code=400, detail="missing video_url")
    job_id = f"job-{uuid.uuid4().hex[:12]}"
    JOBS[job_id] = {"status": "IN_QUEUE", "output": None, "error": None, "queued_at": time.time()}
    await _run_job(job_id, video_url, req.input or {}, req.webhook)
    job = JOBS[job_id]
    return {"id": job_id, "status": job["status"], "output": job["output"], "error": job["error"]}


@app.get("/status/{job_id}")
async def status(job_id: str, request: Request):
    _check_auth(request)
    job = JOBS.get(job_id)
    if not job:
        return {"id": job_id, "status": "error", "error": "job not found"}
    resp = {"id": job_id, "status": job["status"], "output": job["output"], "error": job["error"]}
    if job.get("queued_at") is not None:
        resp["queued_seconds"] = int(time.time() - job["queued_at"])
    return resp


@app.post("/cancel/{job_id}")
async def cancel(job_id: str, request: Request):
    """Cancel a queued job (frees its queue slot). In-flight jobs cannot be
    interrupted mid-inference; they keep running to completion."""
    _check_auth(request)
    job = JOBS.get(job_id)
    if not job:
        return {"id": job_id, "status": "error", "error": "job not found"}
    meta = job.get("meta", {})
    who = (f"job={job_id} user={meta.get('user_id', '-')} task={meta.get('task_id', '-')}")
    if job["status"] == "IN_QUEUE":
        job["status"] = "CANCELLED"
        job["error"] = "cancelled (fallback path)"
        print(f"[bgpu] CANCEL {who} (queued job freed)", flush=True)
        return {"id": job_id, "status": "CANCELLED"}
    print(f"[bgpu] CANCEL {who} ignored (in-flight)", flush=True)
    return {"id": job_id, "status": job["status"], "note": "in-flight, cannot cancel"}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
