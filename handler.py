"""
RunPod Serverless worker for Silent Lip Reader (Auto-AVSR VSR).

Input (job["input"]):
    video_url:    str   — direct URL to a video file (mp4/mov/webm/...). REQUIRED.
    hflip:        bool  — horizontally flip the video (default false). Use if the
                          transcript comes out as gibberish (mirrored source).
    max_seconds:  int   — cap video length (default 40, matches model training).
    nbest:        int   — beam-search hypotheses to return (default 5).
    progress:     bool  — emit per-utterance progress updates (default false).

Output:
    {
        "transcript": "joined text of all recognized utterances",
        "segments": [
            {"text": "...", "start": 0.0, "end": 2.5, "score": -3.2, "nbest": [...]},
            ...
        ],
        "n_segments": 3,
        "no_face": false,
        "hflip": false,
        "detector": "mediapipe",
        "device": "cuda",
    }

Notes:
- Model + tokenizer are loaded ONCE at worker startup (outside the handler).
- The input video is downloaded to a temp file, processed, then deleted.
- Video-only: no audio is used at any point.
"""
import os
import sys
import tempfile
import time
import traceback

import runpod

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "engine"))

# Local model files (baked into the image or via RunPod cached models).
MODELS_DIR = os.environ.get("LIPREAD_MODELS_DIR", os.path.join(HERE, "models"))
DETECTOR = os.environ.get("LIPREAD_DETECTOR", "mediapipe")


def _resolve_device():
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _model_files():
    """Resolve model files: RunPod cached models → local MODELS_DIR → HF download."""
    import glob

    import huggingface_hub

    names = {
        "ckpt": "pytorch_model.pt",
        "sp": "unigram5000.model",
        "dict": "unigram5000_units.txt",
    }
    # 1) RunPod Model Caching: /runpod-volume/huggingface-cache/hub/models--<org>--<name>/snapshots/<hash>/
    cache_roots = sorted(
        set(
            glob.glob("/runpod-volume/huggingface-cache/hub/models--*/snapshots/*/")
        )
    )
    out = {}
    for key, fname in names.items():
        local = os.path.join(MODELS_DIR, fname)
        if os.path.isfile(local):
            out[key] = local
            continue
        cached = next(
            (os.path.join(root, fname) for root in cache_roots if os.path.isfile(os.path.join(root, fname))),
            None,
        )
        if cached:
            out[key] = cached
            continue
        # 3) Cold-start fallback: download from HF (only if no cache configured)
        os.makedirs(MODELS_DIR, exist_ok=True)
        out[key] = huggingface_hub.hf_hub_download(
            repo_id="aaahmet/silent-lip-reader-model", filename=fname
        )
    return out["ckpt"], out["sp"], out["dict"]


print(f"Loading LipReader (device={_resolve_device()}, detector={DETECTOR}) ...", flush=True)
t0 = time.time()

CKPT, SP_MODEL, DICT = _model_files()

# Point the engine at our local model files (never download at cold start).
os.environ["LIPREAD_MODELS_DIR"] = MODELS_DIR
os.environ["LIPREAD_CKPT"] = CKPT

from pipeline import LipReader  # noqa: E402

READER = LipReader(device=_resolve_device(), detector=DETECTOR, enhance=True)
print(f"Model ready in {time.time() - t0:.1f}s", flush=True)


def _download(url, dest):
    import shutil
    import urllib.request

    # Cloudflare behind storage.lipread.pro returns 403 for requests with NO
    # User-Agent header — always send one.
    req = urllib.request.Request(url, headers={"User-Agent": "lipread-worker/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def handler(job):
    job_input = job.get("input") or {}
    video_url = job_input.get("video_url") or job_input.get("url")
    if not video_url:
        return {"error": "Missing 'video_url' in input."}

    hflip = bool(job_input.get("hflip", False))
    max_seconds = int(job_input.get("max_seconds", 40))
    nbest = int(job_input.get("nbest", 5))
    emit_progress = bool(job_input.get("progress", False))

    # Download input video to a temp file
    tmp = tempfile.mktemp(suffix=".mp4")
    try:
        t0 = time.time()
        if video_url.startswith("data:"):
            import base64

            b64 = video_url.split(",", 1)[1]
            with open(tmp, "wb") as f:
                f.write(base64.b64decode(b64))
        else:
            _download(video_url, tmp)
        print(f"[{job['id']}] downloaded {os.path.getsize(tmp)} bytes in {time.time()-t0:.1f}s", flush=True)

        # Diagnostic: verify cv2 can open the downloaded file (0 frames => undecodable)
        try:
            import cv2
            _cap = cv2.VideoCapture(tmp)
            _n = int(_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            _w = int(_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            _h = int(_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[{job['id']}] cv2 open={_cap.isOpened()} frames={_n} {_w}x{_h}", flush=True)
            _cap.release()
        except Exception as e:
            print(f"[{job['id']}] cv2 diag failed: {type(e).__name__}: {e}", flush=True)

        if emit_progress:
            runpod.serverless.progress_update(job, "transcribing")

        t1 = time.time()
        out = READER.transcribe(tmp, nbest=nbest, hflip=hflip, max_seconds=max_seconds)
        print(f"[{job['id']}] transcribed in {time.time()-t1:.1f}s "
              f"({out['n_segments']} segments, {len(out['transcript'])} chars)", flush=True)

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
            "detector": DETECTOR,
            "device": _resolve_device(),
        }
    except Exception as e:
        print(f"[{job['id']}] ERROR: {traceback.format_exc()}", flush=True)
        return {"error": f"{type(e).__name__}: {e}"}
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
