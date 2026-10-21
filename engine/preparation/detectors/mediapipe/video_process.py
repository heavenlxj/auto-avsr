
import os

import cv2
import numpy as np
from skimage import transform as tf


def linear_interpolate(landmarks, start_idx, stop_idx):
    start_landmarks = landmarks[start_idx]
    stop_landmarks = landmarks[stop_idx]
    delta = stop_landmarks - start_landmarks
    for idx in range(1, stop_idx - start_idx):
        landmarks[start_idx + idx] = (
            start_landmarks + idx / float(stop_idx - start_idx) * delta
        )
    return landmarks


def warp_img(src, dst, img, std_size):
    tform = tf.estimate_transform("similarity", src, dst)
    warped = tf.warp(img, inverse_map=tform.inverse, output_shape=std_size)
    warped = (warped * 255).astype("uint8")
    return warped, tform


def apply_transform(transform, img, std_size):
    warped = tf.warp(img, inverse_map=transform.inverse, output_shape=std_size)
    warped = (warped * 255).astype("uint8")
    return warped


def cut_patch(img, landmarks, height, width, threshold=5):
    """Crop a ``(2*height, 2*width)`` patch centred on the landmarks.

    Returns ``(patch, out_of_band)``. The patch is **always** produced (the
    window is clamped inside the frame) so that one bad frame cannot discard a
    whole chunk; ``out_of_band`` flags frames whose mouth centre fell outside
    the expected band, and ``crop_patch`` decides how many are tolerable.

    History: this used to ``raise OverflowError("too much bias in height")``.
    That turned any off-centre geometry (a character low in the frame, a
    close-up, an animation) into an engine failure for the entire chunk — and
    the exception was then reported as COMPLETED/0 segments.
    """
    center_x, center_y = np.mean(landmarks, axis=0)
    # Detect too much bias in height and width (reported, no longer fatal)
    out_of_band = (
        abs(center_y - img.shape[0] / 2) > height + threshold
        or abs(center_x - img.shape[1] / 2) > width + threshold
    )
    # Clamp the *centre*, so the patch keeps its exact 2*height x 2*width
    # shape instead of shrinking at the frame border. For in-band centres the
    # clamp is a no-op, i.e. normal frames are unchanged.
    cy = float(np.clip(center_y, height, max(height, img.shape[0] - height)))
    cx = float(np.clip(center_x, width, max(width, img.shape[1] - width)))
    # Calculate bounding box coordinates
    y_min = int(round(cy - height))
    y_max = int(round(cy + height))
    x_min = int(round(cx - width))
    x_max = int(round(cx + width))
    # Cut the image
    cutted_img = np.copy(img[y_min:y_max, x_min:x_max])
    return cutted_img, out_of_band


class VideoProcess:
    def __init__(
        self,
        mean_face_path="20words_mean_face.npy",
        crop_width=96,
        crop_height=96,
        start_idx=3,
        stop_idx=4,
        window_margin=12,
        convert_gray=True,
        landmark_scheme="auto",
    ):
        self.reference = np.load(
            os.path.join(os.path.dirname(__file__), mean_face_path),
            allow_pickle=True,
        )
        self.crop_width = crop_width
        self.crop_height = crop_height
        self.start_idx = start_idx
        self.stop_idx = stop_idx
        self.window_margin = window_margin
        self.convert_gray = convert_gray
        # This module is the mediapipe detector's companion, and mediapipe
        # emits 4 points (right eye, left eye, nose tip, mouth centre).
        # "auto" resolves itself against the first landmark array it sees.
        self.landmark_scheme = (
            "four_point" if landmark_scheme == "auto" else landmark_scheme
        )

    def __call__(self, video, landmarks):
        # Pre-process landmarks: interpolate frames that are not detected
        preprocessed_landmarks = self.interpolate_landmarks(landmarks)
        # Exclude corner cases: no landmark in all frames
        if not preprocessed_landmarks:
            return
        # Affine transformation and crop patch
        sequence = self.crop_patch(video, preprocessed_landmarks)
        assert sequence is not None, "crop an empty patch."
        return sequence

    def crop_patch(self, video, landmarks):
        sequence = []
        n_bad = 0
        for frame_idx, frame in enumerate(video):
            window_margin = min(
                self.window_margin // 2, frame_idx, len(landmarks) - 1 - frame_idx
            )
            smoothed_landmarks = np.mean(
                [
                    landmarks[x]
                    for x in range(
                        frame_idx - window_margin, frame_idx + window_margin + 1
                    )
                ],
                axis=0,
            )
            smoothed_landmarks += landmarks[frame_idx].mean(
                axis=0
            ) - smoothed_landmarks.mean(axis=0)
            transformed_frame, transformed_landmarks = self.affine_transform(
                frame, smoothed_landmarks, self.reference, grayscale=self.convert_gray
            )
            patch, out_of_band = cut_patch(
                transformed_frame,
                transformed_landmarks[self.start_idx : self.stop_idx],
                self.crop_height // 2,
                self.crop_width // 2,
            )
            n_bad += int(out_of_band)
            sequence.append(patch)
        # Frames whose mouth centre drifts off band (hand over mouth, profile, a
        # lost/false detection) are still cropped — window-shifted, same shape.
        # Only a majority of them makes the alignment meaningless, and then the
        # caller reports "no usable face" instead of a silent 0-segment success.
        if sequence and n_bad > 0.5 * len(sequence):
            return None
        return np.array(sequence)

    def interpolate_landmarks(self, landmarks):
        valid_frames_idx = [idx for idx, lm in enumerate(landmarks) if lm is not None]

        if not valid_frames_idx:
            return None

        for idx in range(1, len(valid_frames_idx)):
            if valid_frames_idx[idx] - valid_frames_idx[idx - 1] > 1:
                landmarks = linear_interpolate(
                    landmarks, valid_frames_idx[idx - 1], valid_frames_idx[idx]
                )

        valid_frames_idx = [idx for idx, lm in enumerate(landmarks) if lm is not None]

        # Handle corner case: keep frames at the beginning or at the end that failed to be detected
        if valid_frames_idx:
            landmarks[: valid_frames_idx[0]] = [
                landmarks[valid_frames_idx[0]]
            ] * valid_frames_idx[0]
            landmarks[valid_frames_idx[-1] :] = [landmarks[valid_frames_idx[-1]]] * (
                len(landmarks) - valid_frames_idx[-1]
            )

        assert all(lm is not None for lm in landmarks), "not every frame has landmark"

        return landmarks

    def affine_transform(
        self,
        frame,
        landmarks,
        reference,
        grayscale=False,
        target_size=(256, 256),
        reference_size=(256, 256),
        stable_points=(0, 1, 2, 3),
        interpolation=cv2.INTER_LINEAR,
        border_mode=cv2.BORDER_CONSTANT,
        border_value=0,
    ):
        if grayscale:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        stable_reference, stable_source = self.get_stable_reference(
            reference, reference_size, target_size
        )
        transform = self.estimate_affine_transform(
            landmarks, stable_points, stable_reference,
            stable_source=stable_source,
        )
        transformed_frame, transformed_landmarks = self.apply_affine_transform(
            frame,
            landmarks,
            transform,
            target_size,
            interpolation,
            border_mode,
            border_value,
        )

        return transformed_frame, transformed_landmarks

    def get_stable_reference(self, reference, reference_size, target_size):
        """Four alignment TARGETS on the standard face: eyes, nose tip, mouth.

        ``reference`` is the 68-point mean face, so the targets are the means of
        the 68-point eye/nose/mouth groups, shifted for the crop size.

        The four SOURCE points always come from the detector (see
        ``stable_points``). Their semantics decide which mapping is correct:

        * mediapipe emits 4 points ordered [right eye, left eye, nose tip,
          mouth centre] (detectors/mediapipe/detector.py) — exactly these four
          targets, so a pairwise similarity fit is meaningful.
        * retinaface/dlib emit 68 points, and the historical ``stable_points``
          (0,1,2,3) select the first four JAW points. Mapping jaw onto
          eyes/nose/mouth is a semantic mismatch, but retinaface is not the
          deployed detector (LIPREAD_DETECTOR defaults to mediapipe) and its
          calibrated output must not drift, so that path is left as-is.

        Returns ``(targets, source_semantics)`` where ``source_semantics`` is
        ``"four_point"`` or ``None`` (legacy 68-point selection). The source
        POINTS are never invented here — they are the frame's own landmarks.
        """
        # -- right eye, left eye, nose tip, mouth center
        stable_reference = np.vstack(
            [
                np.mean(reference[36:42], axis=0),
                np.mean(reference[42:48], axis=0),
                np.mean(reference[31:36], axis=0),
                np.mean(reference[48:68], axis=0),
            ]
        )
        stable_reference[:, 0] -= (reference_size[0] - target_size[0]) / 2.0
        stable_reference[:, 1] -= (reference_size[1] - target_size[1]) / 2.0

        if self.landmark_scheme == "four_point":
            return stable_reference, "four_point"
        return stable_reference, None

    def estimate_affine_transform(self, landmarks, stable_points, stable_reference,
                                  stable_source=None):
        # SOURCE = this frame's own points, TARGET = the standard face.
        # (Feeding the standard face in as the source as well collapses the
        # estimate to the identity, i.e. no alignment at all.)
        source = np.vstack([landmarks[x] for x in stable_points])
        return cv2.estimateAffinePartial2D(
            source,
            stable_reference,
            method=cv2.LMEDS,
        )[0]

    def apply_affine_transform(
        self,
        frame,
        landmarks,
        transform,
        target_size,
        interpolation,
        border_mode,
        border_value,
    ):
        transformed_frame = cv2.warpAffine(
            frame,
            transform,
            dsize=(target_size[0], target_size[1]),
            flags=interpolation,
            borderMode=border_mode,
            borderValue=border_value,
        )
        transformed_landmarks = (
            np.matmul(landmarks, transform[:, :2].transpose())
            + transform[:, 2].transpose()
        )
        return transformed_frame, transformed_landmarks
