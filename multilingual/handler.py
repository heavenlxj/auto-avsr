"""RunPod Serverless worker for non-English lip reading.

One worker image hosts two models and routes on ``input.language``:

* ``zh`` -> CMLR (MPC001 ``CMLR_V_WER8.0`` + Chinese LM, MediaPipe)
* other supported non-English languages -> MultiVSR (Oxford VGG)

Model weights live on the attached RunPod network volume:
``/runpod-volume/models/lipread-multilingual``. The image contains only code
and Python dependencies, so cold-start image pulls stay small.

Input::

    {"input": {"video_url": "...", "language": "it", "max_seconds": 60}}

Output::

    {"transcript": "...", "language": "it", "model": "multivsr",
     "segments": [{"start": 0, "end": 0, "text": "..."}]}

The endpoint is intentionally non-English; ``en`` should continue to use the
existing Auto-AVSR endpoint.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    import runpod
except ImportError:  # cgpu runs the same inference code without the serverless SDK
    runpod = None

WORKER_VERSION = "2026-12-22"


def _env_number(name: str, default, cast, minimum):
    try:
        return max(minimum, cast(os.environ.get(name, str(default))))
    except (TypeError, ValueError):
        return cast(default)


DOWNLOAD_ATTEMPTS = _env_number("LIPREAD_ML_DOWNLOAD_ATTEMPTS", 3, int, 1)
DOWNLOAD_BACKOFF_S = _env_number("LIPREAD_ML_DOWNLOAD_BACKOFF_S", 1.5, float, 0.0)
_DOWNLOAD_SAFE_CHARS = ":/%#?&=@[]!$'()*+,;~.-_"
_DOWNLOAD_UA = "lipread-multilingual-worker/1.0"

MODEL_ROOT = Path(
    os.environ.get("LIPREAD_MULTILINGUAL_MODEL_ROOT", "/runpod-volume/models/lipread-multilingual")
)
MULTIVSR_DIR = Path(os.environ.get("MULTIVSR_DIR", "/app/multivsr"))
MPC_DIR = Path(os.environ.get("MPC_DIR", "/app/mpc001"))

# MultiVSR supports these; zh is intentionally routed to CMLR instead.
MULTIVSR_LANGS = {
    "it", "fr", "es", "pt", "de", "ja", "ru", "pl", "nl", "ca", "tr",
}
CMLR_LANGS = {"zh"}


def _download_once(url: str, dest: Path) -> None:
    from urllib.parse import quote

    # Cloudflare returns 403 without a UA; percent-encode non-ASCII URL chars
    # because urllib encodes the request line as ASCII (Cyrillic/Chinese
    # filenames raised UnicodeEncodeError at 0.0s).
    req = urllib.request.Request(
        quote(url, safe=_DOWNLOAD_SAFE_CHARS),
        headers={"User-Agent": _DOWNLOAD_UA},
    )
    with urllib.request.urlopen(req, timeout=300) as src, dest.open("wb") as out:
        shutil.copyfileobj(src, out)


def _is_retryable_download_error(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (408, 425, 429) or exc.code >= 500
    return isinstance(
        exc,
        (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException),
    )


def _download(url: str, dest: Path) -> None:
    """Download with bounded retries for transient network/5xx errors."""
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            _download_once(url, dest)
            return
        except Exception as exc:
            try:
                dest.unlink(missing_ok=True)
            except OSError:
                pass
            if attempt >= DOWNLOAD_ATTEMPTS or not _is_retryable_download_error(exc):
                raise
            delay = DOWNLOAD_BACKOFF_S * (2 ** (attempt - 1))
            print(
                f"[multilingual] download retry attempt={attempt}/{DOWNLOAD_ATTEMPTS} "
                f"in {delay:.1f}s error={type(exc).__name__}: {exc!r}",
                flush=True,
            )
            if delay:
                time.sleep(delay)


def _has_audio(path: Path) -> bool:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, timeout=30,
    )
    return bool(probe.stdout.strip())


def _ensure_audio(path: Path, work: Path) -> Path:
    """The MultiVSR preprocessor extracts audio; silent clips need a tiny
    silent track so its wavfile.read does not hit pdb/EOF."""
    if _has_audio(path):
        return path
    out = work / "with_silence.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=16000",
            "-i", str(path), "-shortest", "-c:v", "copy", "-c:a", "aac",
            # Input 0 is the generated silence (audio-only); input 1 is the
            # original video. Mapping 0:v:0 here fails for every silent clip.
            "-map", "1:v:0", "-map", "0:a:0", str(out),
        ],
        check=True, timeout=120,
    )
    return out


def _link_cmlr_weights() -> None:
    """The MPC001 config uses paths relative to /app/mpc001. Point those at
    the network volume (symlinks are cheap and survive within the worker)."""
    model_dir = MPC_DIR / "benchmarks/CMLR/models/CMLR_V_WER8.0"
    lm_dir = MPC_DIR / "benchmarks/CMLR/language_models/lm_zh"
    model_dir.mkdir(parents=True, exist_ok=True)
    lm_dir.mkdir(parents=True, exist_ok=True)
    pairs = [
        (MODEL_ROOT / "cmlr/model.pth", model_dir / "model.pth"),
        (MODEL_ROOT / "cmlr/model.json", model_dir / "model.json"),
        (MODEL_ROOT / "cmlr_lm/model.pth", lm_dir / "model.pth"),
        (MODEL_ROOT / "cmlr_lm/model.json", lm_dir / "model.json"),
    ]
    for src, dst in pairs:
        if not src.exists():
            raise FileNotFoundError(f"missing model file: {src}")
        if dst.is_symlink():
            if dst.resolve() == src.resolve():
                continue
            dst.unlink()
        elif dst.exists():
            # cgpu keeps the real CMLR weights under mpc001 already. Never
            # delete a regular file here; only replace symlinks.
            continue
        dst.symlink_to(src)


def _trim_video(path: Path, max_seconds: int, work: Path) -> Path:
    """Apply the same max_seconds cap as the English Auto-AVSR worker.

    Chunked long-video tasks already submit short chunks; this protects the
    direct-upload path and keeps a misconfigured client from paying for (and
    waiting on) the whole file.
    """
    if max_seconds <= 0:
        return path
    out = work / "trimmed.mp4"
    base = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
            "-t", str(max_seconds)]
    copy_cmd = base + ["-c", "copy", "-avoid_negative_ts", "make_zero", str(out)]
    proc = subprocess.run(copy_cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        encode_cmd = base + [
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-c:a", "aac", str(out),
        ]
        subprocess.run(encode_cmd, check=True, timeout=300)
    return out


def _probe_duration(path: Path) -> float:
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=nw=1:nk=1", str(path),
            ],
            capture_output=True, text=True, timeout=30,
        )
        return max(0.0, float((proc.stdout or "").strip() or 0))
    except Exception:
        return 0.0


def _build_segments(text: str, duration: float) -> list[dict]:
    """Give the UI a real timeline instead of a single 0-duration segment.

    CMLR/MultiVSR do not emit word-level timestamps. Split the transcript into
    sentences and distribute the clip duration by character count. For a
    one-sentence result (the common short-clip case) this yields one segment
    covering the whole clip, which is still far better than 00:00-00:00.
    """
    text = (text or "").strip()
    if not text:
        return []
    if duration <= 0:
        return [{"start": 0.0, "end": 0.0, "text": text}]

    parts = [
        p.strip()
        for p in re.split(r"(?<=[.!?。！？…])\s*", text)
        if p.strip()
    ]
    if not parts:
        parts = [text]
    weights = [max(1, len(re.sub(r"\s+", "", p))) for p in parts]
    total = sum(weights)
    segments = []
    cursor = 0.0
    cumulative = 0
    for i, (part, weight) in enumerate(zip(parts, weights)):
        cumulative += weight
        end = duration if i == len(parts) - 1 else round(duration * cumulative / total, 2)
        if end <= cursor:
            end = min(duration, round(cursor + 0.01, 2))
        segments.append({"start": round(cursor, 2), "end": round(end, 2), "text": part})
        cursor = end
    return segments


def _run(cmd: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout,
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "TOKENIZERS_PARALLELISM": "false"},
    )


def _transcribe_cmlr(video: Path, work: Path) -> str:
    _link_cmlr_weights()
    proc = _run(
        [
            sys.executable, "infer.py",
            "config_filename=configs/CMLR_V_WER8.0.ini",
            f"data_filename={video}",
            "detector=mediapipe",
            "gpu_idx=0",
        ],
        cwd=MPC_DIR,
        timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"CMLR inference failed: {proc.stderr[-1500:] or proc.stdout[-1500:]}")
    matches = re.findall(r"^hyp:\s*(.+)$", proc.stdout, flags=re.MULTILINE)
    if not matches:
        raise RuntimeError(f"CMLR produced no hypothesis: {proc.stdout[-1000:]}")
    return matches[-1].strip()


def _pick_crop(prep_dir: Path) -> Path:
    crops = sorted((prep_dir / "pycrop").glob("*/*.avi"), key=lambda p: p.stat().st_size, reverse=True)
    if not crops:
        raise RuntimeError("MultiVSR preprocessing produced no mouth crop")
    return crops[0]


def _transcribe_multivsr(video: Path, language: str, work: Path) -> str:
    prepared = _ensure_audio(video, work)
    prep_dir = work / "prep"
    prep = _run(
        [
            sys.executable, str(MULTIVSR_DIR / "preprocess/run_pipeline.py"),
            "--videofile", str(prepared),
            "--reference", "task",
            "--data_dir", str(prep_dir),
            "--min_track", "10",
            "--num_failed_det", "25",
        ],
        cwd=MULTIVSR_DIR / "preprocess",
        timeout=600,
    )
    if prep.returncode != 0:
        raise RuntimeError(f"MultiVSR preprocess failed: {prep.stderr[-1500:] or prep.stdout[-1500:]}")

    crop = _pick_crop(prep_dir)
    crop_mp4 = work / "crop.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(crop), "-an", "-c:v", "libx264", "-crf", "20",
            "-pix_fmt", "yuv420p", str(crop_mp4),
        ],
        check=True, timeout=120,
    )

    proc = _run(
        [
            sys.executable, "inference.py",
            "--ckpt_path", str(MODEL_ROOT / "multivsr/model.pth"),
            "--visual_encoder_ckpt_path", str(MODEL_ROOT / "multivsr/feature_extractor.pth"),
            "--fpath", str(crop_mp4),
            "--device", "cuda",
            "--fp16", "True",
            "--beam_size", "20",
            "--lang_id", language,
        ],
        cwd=MULTIVSR_DIR,
        timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"MultiVSR inference failed: {proc.stderr[-1500:] or proc.stdout[-1500:]}")
    matches = re.findall(r"^Transcription:\s*(.+)$", proc.stdout, flags=re.MULTILINE)
    if not matches:
        raise RuntimeError(f"MultiVSR produced no transcript: {proc.stdout[-1000:]}")
    return matches[-1].strip()


def run_inference(job_input: dict) -> dict:
    """Shared entry point for the RunPod handler and the cgpu HTTP server."""
    url = job_input.get("video_url") or job_input.get("url")
    language = str(job_input.get("language") or "").strip().lower()
    if not url:
        return {"error": "Missing 'video_url' in input."}
    if language == "en":
        return {"error": "English is served by the Auto-AVSR endpoint; use language != en."}
    if language not in MULTIVSR_LANGS | CMLR_LANGS:
        return {"error": f"Unsupported language: {language or '<empty>'}"}

    try:
        max_seconds = int(job_input.get("max_seconds") or 0)
    except (TypeError, ValueError):
        max_seconds = 0

    with tempfile.TemporaryDirectory(prefix="lipread-ml-") as tmp:
        work = Path(tmp)
        video = work / "input.mp4"
        try:
            _download(url, video)
            if max_seconds > 0:
                video = _trim_video(video, max_seconds, work)
            if language in CMLR_LANGS:
                text = _transcribe_cmlr(video, work)
                model = "cmlr"
            else:
                text = _transcribe_multivsr(video, language, work)
                model = "multivsr"
            duration = _probe_duration(video)
            if duration <= 0:
                try:
                    duration = float(job_input.get("video_duration") or 0)
                except (TypeError, ValueError):
                    duration = 0.0
            return {
                "transcript": text,
                "language": language,
                "model": model,
                "segments": _build_segments(text, duration),
                "error": None,
            }
        except Exception as exc:
            return {
                "error": f"{type(exc).__name__}: {exc}",
                "language": language,
            }


def handler(job):
    return run_inference(job.get("input") or {})


if __name__ == "__main__":
    if runpod is None:
        raise SystemExit("runpod SDK is not installed; run server.py for the cgpu service")
    runpod.serverless.start({"handler": handler})
