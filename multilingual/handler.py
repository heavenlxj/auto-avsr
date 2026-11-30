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

import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import runpod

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


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(
        url, headers={"User-Agent": "lipread-multilingual-worker/1.0"}
    )
    with urllib.request.urlopen(req, timeout=300) as src, dest.open("wb") as out:
        shutil.copyfileobj(src, out)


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
            "-map", "0:v:0", "-map", "1:a:0", str(out),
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
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)


def _run(cmd: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout,
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "TOKENIZERS_PARALLELISM": "false"},
    )


def _transcribe_cmlr(video: Path, work: Path) -> str:
    _link_cmlr_weights()
    proc = _run(
        [
            "python", "infer.py",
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
            "python", str(MULTIVSR_DIR / "preprocess/run_pipeline.py"),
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
            "python", "inference.py",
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


def handler(job):
    job_input = job.get("input") or {}
    url = job_input.get("video_url") or job_input.get("url")
    language = str(job_input.get("language") or "").strip().lower()
    if not url:
        return {"error": "Missing 'video_url' in input."}
    if language == "en":
        return {"error": "English is served by the Auto-AVSR endpoint; use language != en."}
    if language not in MULTIVSR_LANGS | CMLR_LANGS:
        return {"error": f"Unsupported language: {language or '<empty>'}"}

    with tempfile.TemporaryDirectory(prefix="lipread-ml-") as tmp:
        work = Path(tmp)
        video = work / "input.mp4"
        try:
            _download(url, video)
            if language in CMLR_LANGS:
                text = _transcribe_cmlr(video, work)
                model = "cmlr"
            else:
                text = _transcribe_multivsr(video, language, work)
                model = "multivsr"
            return {
                "transcript": text,
                "language": language,
                "model": model,
                "segments": [{"start": 0, "end": 0, "text": text}],
                "error": None,
            }
        except Exception as exc:
            return {
                "error": f"{type(exc).__name__}: {exc}",
                "language": language,
            }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
