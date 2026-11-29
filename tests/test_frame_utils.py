"""Unit tests for the frame cap that fixes the 4K OOM.

No torch/mediapipe import here: only the pure cv2/numpy helper. The real
``load_video`` calls it on every retained frame; keeping the helper standalone
makes the memory contract testable without loading the model.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine")
)

from frame_utils import cap_frame_dim  # noqa: E402


def test_4k_landscape_is_capped_to_960():
    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)

    out = cap_frame_dim(frame, 960)

    assert out.shape == (540, 960, 3)
    assert out.dtype == np.uint8


def test_4k_portrait_caps_the_long_side():
    frame = np.zeros((3840, 2160, 3), dtype=np.uint8)

    out = cap_frame_dim(frame, 960)

    assert out.shape == (960, 540, 3)


def test_small_frame_is_returned_untouched():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    out = cap_frame_dim(frame, 960)

    assert out is frame


def test_disabled_cap_returns_input():
    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)

    out = cap_frame_dim(frame, 0)

    assert out is frame


def test_aspect_ratio_is_preserved():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    out = cap_frame_dim(frame, 640)

    h, w = out.shape[:2]
    assert max(h, w) == 640
    assert abs((w / h) - (1920 / 1080)) < 0.01
