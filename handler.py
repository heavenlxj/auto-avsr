"""
RunPod Serverless worker for Silent Lip Reader (Auto-AVSR VSR).

Input (job["input"]):
    video_url:    str   — direct URL to a video file (mp4/mov/webm/...). REQUIRED.
    hflip:        bool  — horizontally flip the video (default false). Use if the
                          transcript comes out as gibberish (mirrored source).
    max_seconds:  int   — cap video length (default 60; backend passes the real
                          video length so long clips are NOT truncated at 40s.
                          Model is trained on <=40s; longer clips still work
                          but WER may be slightly higher).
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
HF_REPO_ID = "aaahmet/silent-lip-reader-model"


def _download_model_file(filename: str, dest: str) -> None:
    """Fallback: direct HTTP download from the HF model repo.

    Avoids huggingface_hub's filelock cache layer, which on RunPod cold starts
    can print a noisy-but-harmless
    ``Exception ignored in: BaseFileLock.__del__`` traceback during GC.
    Tokenizer files (~400KB total) are fetched once per cold start into
    MODELS_DIR; the large weight should come from the RunPod model cache.
    """
    import urllib.request

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = f"https://huggingface.co/{HF_REPO_ID}/resolve/main/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "lipread-worker/1.0"})
    tmp = f"{dest}.part"
    try:
        with urllib.request.urlopen(req, timeout=300) as src, open(tmp, "wb") as out:
            import shutil

            shutil.copyfileobj(src, out)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _resolve_device():
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _model_files():
    """Resolve model files: local baked files → RunPod cache → direct HTTP."""
    import glob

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
        # 3) Cold-start fallback: direct HTTP into MODELS_DIR (no HF filelock)
        _download_model_file(fname, local)
        out[key] = local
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
    from urllib.parse import quote

    # Cloudflare behind storage.lipread.pro returns 403 for requests with NO
    # User-Agent header — always send one. URL-encode non-ASCII chars too
    # (Unicode filenames crash urllib's ascii request-line encoding).
    safe = ":/%#?&=@[]!$'()*+,;~.-_"
    req = urllib.request.Request(quote(url, safe=safe), headers={"User-Agent": "lipread-worker/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def handler(job):
    job_input = job.get("input") or {}
    video_url = job_input.get("video_url") or job_input.get("url")
    if not video_url:
        return {"error": "Missing 'video_url' in input."}

    # Identity metadata passed through by the main backend — join logs back
    # to tasks by task_id.
    who = (f"job={job['id']} user={job_input.get('user_id', '-')} "
           f"task={job_input.get('task_id', '-')} file={job_input.get('filename', '-')}")
    print(f"[runpod] RUN {who} dur={job_input.get('video_duration')}s "
          f"size={job_input.get('file_size')}", flush=True)

    hflip = bool(job_input.get("hflip", False))
    # Backend passes the real video length (max_seconds = duration+1). Default
    # 60 covers product limit (MAX_VIDEO_DURATION_SEC=60) without truncating
    # clips longer than the model's 40s training window.
    max_seconds = int(job_input.get("max_seconds", 60))
    nbest = int(job_input.get("nbest", 5))
    emit_progress = bool(job_input.get("progress", False))

    # Download input video to a temp file
    tmp = tempfile.mktemp(suffix=".mp4")
    t_start = time.time()
    try:
        t0 = time.time()
        if video_url.startswith("data:"):
            import base64

            b64 = video_url.split(",", 1)[1]
            with open(tmp, "wb") as f:
                f.write(base64.b64decode(b64))
        else:
            _download(video_url, tmp)
        print(f"[runpod] {who} downloaded {os.path.getsize(tmp)} bytes in {time.time()-t0:.1f}s", flush=True)

        # Diagnostic: verify cv2 can open the downloaded file (0 frames => undecodable)
        try:
            import cv2
            _cap = cv2.VideoCapture(tmp)
            _n = int(_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            _w = int(_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            _h = int(_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[runpod] {who} cv2 open={_cap.isOpened()} frames={_n} {_w}x{_h}", flush=True)
            _cap.release()
        except Exception as e:
            print(f"[runpod] {who} cv2 diag failed: {type(e).__name__}: {e}", flush=True)

        if emit_progress:
            runpod.serverless.progress_update(job, "transcribing")

        t1 = time.time()
        out = READER.transcribe(tmp, nbest=nbest, hflip=hflip, max_seconds=max_seconds)
        print(f"[runpod] {who} transcribed in {time.time()-t1:.1f}s "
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

        result = {
            "transcript": (out.get("transcript") or "").strip(),
            "segments": segments,
            "n_segments": out.get("n_segments", len(segments)),
            "no_face": bool(out.get("no_face", False)),
            "hflip": hflip,
            "detector": DETECTOR,
            "device": _resolve_device(),
        }
        print(f"[runpod] DONE {who} status=COMPLETED elapsed={time.time()-t_start:.1f}s "
              f"({len(segments)} segs, {len(result['transcript'])} chars)", flush=True)
        return result
    except Exception as e:
        print(f"[runpod] {who} ERROR elapsed={time.time()-t_start:.1f}s: {traceback.format_exc()}", flush=True)
        return {"error": f"{type(e).__name__}: {e}"}
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
