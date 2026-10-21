"""Worker inference failure classification.

A worker answer of "0 segments" is ambiguous:

* *this video has no usable face* — a truthful empty result, which must not be
  charged and must not be retried forever; or
* *the engine broke* — undecodable input, failing ffmpeg, CUDA/torch/OOM error —
  which must surface as FAILED so the API callers can retry the chunk or fall
  back to another provider, instead of being reported as a silent success.

Only the signals below originate in the face/crop domain. Anything else is an
engine fault. Before this existed, ``pipeline._transcribe_norm`` caught
``Exception`` and returned ``no_face=True`` for *everything*, so an engine fault
was reported as "COMPLETED, 0 segments" and then billed.

This module deliberately has no imports: the classification is unit tested
without loading torch, mediapipe or retinaface.
"""

# Substring match (case-insensitive) against the exception message.
NO_FACE_SIGNALS = (
    "cannot detect any frames",      # detector found no face in any frame
    "crop an empty patch",           # mouth alignment meaningless (>50% off-band)
    "not every frame has landmark",  # landmarks could not be completed at all
    "no usable face",                # explicit from preprocessing
)


def is_no_face_failure(exc: BaseException) -> bool:
    """True only for the face-domain signals above."""
    msg = str(exc).lower()
    return any(sig in msg for sig in NO_FACE_SIGNALS)
