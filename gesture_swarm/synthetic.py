"""Synthetic hand landmarks for tests and scripted demos.

Builds a plausible 21-point MediaPipe hand for each gesture, then rotates,
scales, and places it in the image. Real hands are messier; the tests use these
to pin down the rules, and real recordings are for tuning thresholds.
"""

from __future__ import annotations

import math

import numpy as np

from .gestures import Gesture

# Hand frame: wrist at origin, fingers point toward -y (up in the image).
_THUMB_OUT = [(-0.12, -0.08), (-0.22, -0.16), (-0.30, -0.24), (-0.38, -0.32)]
_THUMB_TUCKED = [(-0.12, -0.08), (-0.18, -0.18), (-0.12, -0.28), (-0.03, -0.33)]
_THUMB_UP = [(-0.12, -0.08), (-0.22, -0.22), (-0.27, -0.42), (-0.30, -0.62)]
_THUMB_PINCH = [(-0.12, -0.08), (-0.22, -0.18), (-0.27, -0.38), (-0.24, -0.61)]

_EXTENDED = {
    "index": [(-0.12, -0.40), (-0.13, -0.55), (-0.135, -0.65), (-0.14, -0.74)],
    "middle": [(-0.02, -0.42), (-0.02, -0.58), (-0.02, -0.69), (-0.02, -0.79)],
    "ring": [(0.08, -0.40), (0.09, -0.54), (0.095, -0.64), (0.10, -0.72)],
    "pinky": [(0.17, -0.36), (0.19, -0.47), (0.20, -0.55), (0.21, -0.62)],
}
_CURLED = {
    "index": [(-0.12, -0.40), (-0.13, -0.55), (-0.10, -0.47), (-0.09, -0.40)],
    "middle": [(-0.02, -0.42), (-0.02, -0.58), (0.01, -0.49), (0.01, -0.42)],
    "ring": [(0.08, -0.40), (0.09, -0.54), (0.11, -0.46), (0.11, -0.40)],
    "pinky": [(0.17, -0.36), (0.19, -0.47), (0.20, -0.41), (0.20, -0.36)],
}
_INDEX_PINCH = [(-0.12, -0.40), (-0.13, -0.52), (-0.17, -0.60), (-0.22, -0.63)]

_SHAPES: dict[Gesture, tuple[list, set[str]]] = {
    # gesture: (thumb points, extended fingers)
    Gesture.OPEN_PALM: (_THUMB_OUT, {"index", "middle", "ring", "pinky"}),
    Gesture.FIST: (_THUMB_TUCKED, set()),
    Gesture.POINT: (_THUMB_TUCKED, {"index"}),
    Gesture.PEACE: (_THUMB_TUCKED, {"index", "middle"}),
    Gesture.THUMBS_UP: (_THUMB_UP, set()),
    Gesture.PINCH: (_THUMB_PINCH, {"middle", "ring", "pinky"}),
    Gesture.NONE: (_THUMB_TUCKED, {"index", "ring"}),
}


def synthetic_hand(
    gesture: Gesture,
    center: tuple[float, float] = (0.5, 0.8),
    scale: float = 0.35,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Return (21, 3) normalized landmarks.

    `center` is where the wrist sits in the image. `angle_deg` rotates the hand
    clockwise on screen: 0 points the fingers up, 90 points them right.
    """
    thumb, up = _SHAPES[gesture]
    pts = [(0.0, 0.0)] + list(thumb)
    for finger in ("index", "middle", "ring", "pinky"):
        if gesture == Gesture.PINCH and finger == "index":
            pts += _INDEX_PINCH
        else:
            pts += _EXTENDED[finger] if finger in up else _CURLED[finger]

    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    xy = (np.array(pts) @ rot.T) * scale + np.array(center)
    return np.column_stack([xy, np.zeros(len(xy))])
