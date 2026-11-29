"""Regression test: mouth-crop guard must tolerate outlier frames.

Run (worker interpreter):
    /home/ubuntu/envs/lipread/bin/python tests/test_crop_guard.py
Locally:
    ~/miniconda3/envs/kin/bin/python runpod-worker/tests/test_crop_guard.py

History
-------
`cut_patch()` used to `raise OverflowError("too much bias in height")` when a
single frame's warped mouth-centre left the band |y-128| <= 53, and
`crop_patch()` had no per-frame tolerance, so ONE bad frame discarded the whole
chunk. The exception was then swallowed upstream as `no_face=True` +
`n_segments=0` and still reported `COMPLETED` (see the 2026-10-15 task
`5d1f3984-406e-42a4-93fe-3f67bcc246ac` incident).

What is asserted here (no re-implementation of the guard — the worker's own
`cut_patch` / `VideoProcess` are loaded from the file under test):

  A. boundary table: out-of-band centres return a legal, fixed-size patch with
     `out_of_band=True` instead of raising; in-band centres are byte-identical
     to the historical box-clipping formula (no behaviour drift for normal frames)
  B. `crop_patch` tolerance: a minority of bad frames is cropped and kept;
     a majority returns None ("no usable face")
  C. `__call__` propagates B (majority-bad -> AssertionError -> upstream no_face)
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.dirname(HERE)
CANDIDATES = [
    os.path.join(WORKER, "engine/preparation/detectors/mediapipe/video_process.py"),
    os.path.join(WORKER, "engine/preparation/detectors/retinaface/video_process.py"),
]

FRAME = np.zeros((256, 256, 3), dtype="uint8")
HALF = 48          # crop_height // 2 == crop_width // 2
BAND_LO, BAND_HI = 75, 181   # |y - 128| <= HALF + 5

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  — ' + detail) if detail else ''}")


def load(path):
    spec = importlib.util.spec_from_file_location("vp_under_test", path)
    assert spec and spec.loader, f"cannot load {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def legacy_box(img, center_y, center_x, height, width):
    """The ORIGINAL box-clipping formula, kept only as a reference for the
    in-band equality check (it is not used by production code any more)."""
    y_min = int(round(np.clip(center_y - height, 0, img.shape[0])))
    y_max = int(round(np.clip(center_y + height, 0, img.shape[0])))
    x_min = int(round(np.clip(center_x - width, 0, img.shape[1])))
    x_max = int(round(np.clip(center_x + width, 0, img.shape[1])))
    return img[y_min:y_max, x_min:x_max]


def probes_and_expected():
    """y value -> (did the OLD code raise?, expected out_of_band flag now)"""
    return [
        (20.0, True, True),      # far above the frame
        (74.9, True, True),      # just outside the band
        (75.0, False, False),    # band edge, accepted before
        (128.0, False, False),   # frame centre
        (157.8, False, False),   # mean-face mouth centre (the normal case)
        (181.0, False, False),   # band edge, accepted before
        (181.1, True, True),     # just outside the band
        (240.0, True, True),     # far below the frame
    ]


def run_for(path, label):
    mod = load(path)
    cut_patch = mod.cut_patch
    VideoProcess = mod.VideoProcess

    # ── A. boundary table ────────────────────────────────────────────────────
    for y, raised_before, expect_flag in probes_and_expected():
        lm = np.array([[128.0, y]])
        try:
            patch, flag = cut_patch(FRAME, lm, HALF, HALF)
        except Exception as e:  # noqa: BLE001 - the failure mode under repair
            check(f"{label} A y={y:6.1f} no longer raises", False, f"raised {type(e).__name__}")
            continue
        check(
            f"{label} A y={y:6.1f} legal patch + flag",
            patch.shape == (2 * HALF, 2 * HALF, 3) and flag == expect_flag,
            f"shape={patch.shape} out_of_band={flag} (was raise={raised_before})",
        )

    # in-band centres must be byte-identical to the old formula
    for y in (75.0, 128.0, 157.8, 181.0):
        patch, _ = cut_patch(FRAME, np.array([[128.0, y]]), HALF, HALF)
        ref = legacy_box(FRAME, y, 128.0, HALF, HALF)
        check(f"{label} A y={y:6.1f} identical to legacy box", np.array_equal(patch, ref))

    # ── B. crop_patch tolerance (injected warped mouth centre) ───────────────
    class InjectedLandmarks(VideoProcess):
        """Identity affine transform, so the mouth keypoint handed to
        cut_patch() is exactly the y we script. The guard itself is the real
        one from the file under test."""

        def affine_transform(self, frame, landmarks, reference, grayscale=False, **kw):
            return frame, np.asarray(landmarks, dtype="float64")

    def crop(ys):
        proc = InjectedLandmarks(convert_gray=False)
        # mediapipe emits 4 keypoints, retinaface 68 — size the injected array so
        # the detector's own [start_idx:stop_idx] slice is never empty.
        rows = max(4, int(getattr(proc, "stop_idx", 4)) + 1)
        video = [np.zeros((256, 256, 3), dtype="uint8") for _ in ys]
        # identical keypoints per frame -> window smoothing preserves the y
        landmarks = [np.array([[128.0, y]] * rows) for y in ys]
        return proc.crop_patch(video, landmarks)

    good = [157.8] * 10
    out = crop(good)
    check(
        f"{label} B all-good frames -> (10,96,96,3)",
        out is not None and out.shape == (10, 2 * HALF, 2 * HALF, 3),
        f"shape={None if out is None else out.shape}",
    )

    mostly_good = [157.8] * 9 + [240.0]          # 10 % bad: the real-world case
    out = crop(mostly_good)
    check(
        f"{label} B 1/10 bad frames -> chunk survives",
        out is not None and out.shape == (10, 2 * HALF, 2 * HALF, 3),
        f"shape={None if out is None else out.shape}",
    )

    half_bad = [157.8] * 4 + [240.0] * 4         # 50 %: still tolerated (not > 50 %)
    out = crop(half_bad)
    check(
        f"{label} B 4/8 bad frames (exactly 50%) -> tolerated",
        out is not None and out.shape == (8, 2 * HALF, 2 * HALF, 3),
        f"shape={None if out is None else out.shape}",
    )

    mostly_bad = [240.0] * 6 + [157.8] * 4       # 60 % bad: meaningless alignment
    check(f"{label} B 6/10 bad frames -> None (no usable face)", crop(mostly_bad) is None)

    # ── C. __call__ propagates B ────────────────────────────────────────────
    # 20 frames so retinaface's own `len(landmarks) < window_margin(12)` early
    # return does not fire first (it returns None before the crop).
    call_bad = [240.0] * 12 + [157.8] * 8
    proc = InjectedLandmarks(convert_gray=False)
    rows = max(4, int(getattr(proc, "stop_idx", 4)) + 1)
    video = [np.zeros((256, 256, 3), dtype="uint8") for _ in call_bad]
    landmarks = [np.array([[128.0, y]] * rows) for y in call_bad]
    raised = False
    try:
        proc(video, landmarks)
    except AssertionError as e:
        raised = "empty patch" in str(e)
    except Exception as e:  # noqa: BLE001
        raised = False
        print(f"      unexpected {type(e).__name__}: {e}")
    check(f"{label} C majority-bad -> AssertionError('crop an empty patch')", raised)


def main():
    for path in CANDIDATES:
        if not os.path.isfile(path):
            continue
        run_for(path, os.path.basename(os.path.dirname(path)))

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        print("FAILED:")
        for name, _, detail in failed:
            print(f"  - {name} {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
