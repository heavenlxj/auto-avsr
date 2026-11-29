"""Regression test: a face failure must not be reported as an engine fault, and
an engine fault must not be reported as a face failure.

Why this matters (incident 2026-10-15, task ``5d1f3984-406e-42a4-93fe-3f67bcc246ac``)
----------------------------------------------------------------------------------------
``pipeline._transcribe_norm`` caught ``Exception`` and answered
``{"no_face": True, "n_segments": 0}`` for *every* failure, and the worker then
reported ``COMPLETED``. Two consequences:

* a crop failure (``OverflowError: too much bias in height``) looked like
  "no face detected" and the chunk was billed as delivered;
* a genuine engine fault (undecodable file, failing ffmpeg, CUDA/OOM) would also
  have been reported as a truthful "no face", hiding a broken worker.

Now only the face-domain signals classify as ``no_face``; everything else
propagates so the worker answers ``FAILED`` and the backend retries or falls
back. This test guards the classification table and its wiring.

Run:
    ~/miniconda3/envs/kin/bin/python runpod-worker/tests/test_no_face_classification.py
    /home/ubuntu/envs/lipread/bin/python tests/test_no_face_classification.py   # on bgpu
"""
import importlib.util
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.dirname(HERE)
ENGINE = os.path.join(WORKER, "engine")
PIPELINE = os.path.join(ENGINE, "pipeline.py")

# The messages the worker can actually raise, with the file that raises them.
# Verbatim on purpose: if the assert is reworded, this test fails so the table in
# engine/inference_errors.py gets updated with it.
FACE_MESSAGE_SOURCES = [
    ("Cannot detect any frames in the video",
     "preparation/detectors/mediapipe/detector.py"),
    ("crop an empty patch.",
     "preparation/detectors/mediapipe/video_process.py"),
    ("crop an empty patch.",
     "preparation/detectors/retinaface/video_process.py"),
    ("not every frame has landmark",
     "preparation/detectors/mediapipe/video_process.py"),
    ("not every frame has landmark",
     "preparation/detectors/retinaface/video_process.py"),
]

# Engine-side failures seen in this pipeline's history: none may classify as
# "no face". They must reach the caller as FAILED (retry / fall back).
ENGINE_FAULTS = [
    OverflowError("too much bias in height"),          # legacy crop guard
    RuntimeError("no frames read from video"),         # undecodable input
    RuntimeError("ffmpeg normalize failed rc=1 out_size=-1"),
    RuntimeError("CUDA out of memory. Tried to allocate 2.20 GiB"),
    RuntimeError("CUDA error: unspecified launch failure"),
    RuntimeError("worker killed: OOM"),
    ValueError("could not broadcast input array from shape (96,96,3)"),
    KeyError("pytorch_model.pt"),
    "",                                                # empty message
]

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  — ' + detail) if detail else ''}")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader, f"cannot load {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    errors = load(os.path.join(ENGINE, "inference_errors.py"), "inference_errors")
    is_no_face = errors.is_no_face_failure

    # ── the face-domain table ────────────────────────────────────────────────
    for msg, src in FACE_MESSAGE_SOURCES:
        check(f"face signal classifies as no_face: {msg!r}", is_no_face(AssertionError(msg)))
        path = os.path.join(ENGINE, src)
        with open(path) as fh:
            text = fh.read()
        check(f"signal still raised in {src}", msg in text)

    # signals must be matched case-insensitively (detectors differ in casing)
    check(
        "case-insensitive match",
        is_no_face(AssertionError("cannot detect any frames in the video")),
    )

    # ── engine faults must NOT classify as no_face ───────────────────────────
    for exc in ENGINE_FAULTS:
        label = f"{type(exc).__name__}({str(exc)[:40]!r})"
        check(f"engine fault -> FAILED path: {label}", is_no_face(exc) is False)

    # ── single source of truth for the delivered copy ───────────────────────
    delivered = os.path.normpath(
        os.path.join(HERE, "..", "..", "ops", "worker-patches", "inference_errors.py")
    )
    if os.path.isfile(delivered):
        with open(delivered, "rb") as fh:
            want = fh.read()
        with open(os.path.join(ENGINE, "inference_errors.py"), "rb") as fh:
            have = fh.read()
        check("ops/worker-patches copy is identical to engine/ copy", want == have)
    else:
        print("SKIP  ops/worker-patches copy not present (expected inside the image)")

    # ── wiring: pipeline.py must route through the classifier ────────────────
    with open(PIPELINE) as fh:
        src = fh.read()

    check("pipeline imports the classifier",
          re.search(r"^from inference_errors import is_no_face_failure$", src, re.M) is not None)

    # the no_face payload must be guarded: an `except ... as e:` + classifier
    # test must appear between the except and the return.
    m = re.search(
        r"except Exception as e:\s*\n(?P<body>(?:\s*#.*\n|\s*\n|[ \t]+\S.*\n)*?)\s*return \{"
        r"[^}]*\"no_face\": True",
        src,
    )
    check("no_face payload is guarded by is_no_face_failure",
          m is not None and "if not is_no_face_failure(e):" in m.group("body") and "raise" in m.group("body"),
          "unguarded 'except Exception' -> no_face=True is the original bug")

    # no bare `except Exception:` may swallow errors around the crop call
    check("no unguarded 'except Exception:' left in _transcribe_norm",
          not re.search(r"except Exception:\s*\n\s*(?:#.*\n\s*)*?return \{[^}]*\"no_face\"", src))

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        print("FAILED:")
        for name, _, detail in failed:
            print(f"  - {name} {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
