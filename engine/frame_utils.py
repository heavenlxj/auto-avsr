"""Frame-size helpers for the Auto-AVSR reader.

The lip-reading model consumes a 96x96 mouth ROI, but the pipeline used to
keep every decoded frame at its original resolution until ``np.stack``. A
3840x2160 frame is ~24.9 MB; a 58 s clip at 25 fps therefore needed ~34 GB
for the list and another copy while stacking. That OOMed the GPU host and
looked like a tunnel outage.

Cap the long side before storing frames. The default 960 leaves a 4K
landscape face (face height ~25% of the frame) at ~135 px, comfortably above
the 96 px ROI; 640 would put it at ~90 px, so 960 is the safer floor.
Set ``LIPREAD_MAX_FRAME_DIM=0`` to disable the cap (rollback lever).
"""

from __future__ import annotations

import cv2
import numpy as np

DEFAULT_MAX_FRAME_DIM = 960


def cap_frame_dim(
    frame: np.ndarray, max_dim: int = DEFAULT_MAX_FRAME_DIM
) -> np.ndarray:
    """Downscale ``frame`` so its longest side is at most ``max_dim``.

    ``max_dim <= 0`` disables the cap. Aspect ratio is preserved and the
    original array is returned untouched when it already fits, so callers do
    not pay a copy for ordinary 720p/1080p inputs.
    """
    if max_dim <= 0 or frame is None:
        return frame
    height, width = frame.shape[:2]
    longest = max(height, width)
    if longest <= max_dim:
        return frame
    scale = max_dim / float(longest)
    target = (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale))),
    )
    return cv2.resize(frame, target, interpolation=cv2.INTER_AREA)
