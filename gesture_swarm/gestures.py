"""Turn MediaPipe hand landmarks into discrete gestures.

Input is 21 points (x, y, z) in MediaPipe's landmark order, with x and y
normalized to the image (0..1, y pointing down). Everything here is plain
geometry on those points, so it runs in microseconds and is easy to test with
synthetic hands.

The rules only use distance ratios, so they don't care how big the hand is in
the frame or how it's rotated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class Gesture(str, Enum):
    NONE = "none"
    OPEN_PALM = "open_palm"
    FIST = "fist"
    POINT = "point"
    PINCH = "pinch"
    PEACE = "peace"
    THUMBS_UP = "thumbs_up"


# MediaPipe hand landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# finger name -> (pip, tip)
FINGERS: dict[str, tuple[int, int]] = {
    "index": (INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_PIP, MIDDLE_TIP),
    "ring": (RING_PIP, RING_TIP),
    "pinky": (PINKY_PIP, PINKY_TIP),
}

# Pairs of landmarks to draw lines between (for the HUD)
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass(frozen=True)
class GestureConfig:
    # A finger counts as extended when its tip is this much farther from the
    # wrist than its PIP joint. Curled fingers fold the tip back toward the palm.
    extend_ratio: float = 1.15
    # Thumb counts as extended when its tip is this far from the index MCP,
    # measured in palm lengths (wrist to middle MCP).
    thumb_reach: float = 0.45
    # Pinch: thumb tip and index tip closer than this many palm lengths...
    pinch_ratio: float = 0.35
    # ...and the index tip held out away from the palm, so a fist with the
    # thumb resting on the index finger doesn't count as a pinch.
    pinch_reach: float = 1.2
    # How much ratio margin maps to full confidence.
    confidence_span: float = 0.25


@dataclass(frozen=True)
class GestureReading:
    gesture: Gesture
    confidence: float
    # Normalized image point the gesture "points at": the pinch midpoint for
    # PINCH, otherwise the index fingertip.
    pointer: tuple[float, float]
    # Unit vector from index MCP to index tip, in image coordinates
    # (x right, y down). Used by POINT.
    direction: tuple[float, float]
    extended: dict[str, bool] = field(default_factory=dict)


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def classify(landmarks: np.ndarray, config: GestureConfig = GestureConfig()) -> GestureReading:
    """Classify one hand. `landmarks` is shaped (21, 2) or (21, 3)."""
    pts = np.asarray(landmarks, dtype=np.float64)
    if pts.shape[0] != 21:
        raise ValueError(f"expected 21 landmarks, got {pts.shape[0]}")
    xy = pts[:, :2]

    wrist = xy[WRIST]
    palm = _dist(wrist, xy[MIDDLE_MCP])
    if palm < 1e-6:
        return GestureReading(Gesture.NONE, 0.0, (float(wrist[0]), float(wrist[1])), (0.0, 0.0))

    # Finger extension from tip/PIP distance ratios
    extended: dict[str, bool] = {}
    margins: dict[str, float] = {}
    for name, (pip, tip) in FINGERS.items():
        ratio = _dist(xy[tip], wrist) / max(_dist(xy[pip], wrist), 1e-9)
        extended[name] = ratio > config.extend_ratio
        margins[name] = abs(ratio - config.extend_ratio)

    thumb_dist = _dist(xy[THUMB_TIP], xy[INDEX_MCP]) / palm
    extended["thumb"] = thumb_dist > config.thumb_reach
    margins["thumb"] = abs(thumb_dist - config.thumb_reach)

    direction_vec = xy[INDEX_TIP] - xy[INDEX_MCP]
    norm = np.linalg.norm(direction_vec)
    direction = (float(direction_vec[0] / norm), float(direction_vec[1] / norm)) if norm > 1e-9 else (0.0, 0.0)
    index_tip = (float(xy[INDEX_TIP][0]), float(xy[INDEX_TIP][1]))

    # Pinch has priority over everything else
    pinch_dist = _dist(xy[THUMB_TIP], xy[INDEX_TIP]) / palm
    index_reach = _dist(xy[INDEX_TIP], wrist) / palm
    if pinch_dist < config.pinch_ratio and index_reach > config.pinch_reach:
        mid = (xy[THUMB_TIP] + xy[INDEX_TIP]) / 2
        conf = min(
            (config.pinch_ratio - pinch_dist) / config.pinch_ratio,
            (index_reach - config.pinch_reach) / config.confidence_span,
            1.0,
        )
        return GestureReading(Gesture.PINCH, float(max(conf, 0.0)), (float(mid[0]), float(mid[1])), direction, extended)

    four = [extended[f] for f in ("index", "middle", "ring", "pinky")]
    n_up = sum(four)

    def conf_from(names: tuple[str, ...]) -> float:
        return float(np.clip(min(margins[n] for n in names) / config.confidence_span, 0.0, 1.0))

    fingers = ("index", "middle", "ring", "pinky")
    if n_up == 4:
        gesture, conf = Gesture.OPEN_PALM, conf_from(fingers)
    elif four == [True, False, False, False]:
        gesture, conf = Gesture.POINT, conf_from(fingers)
    elif four == [True, True, False, False]:
        gesture, conf = Gesture.PEACE, conf_from(fingers)
    elif n_up == 0 and extended["thumb"]:
        gesture, conf = Gesture.THUMBS_UP, conf_from(fingers + ("thumb",))
    elif n_up == 0:
        gesture, conf = Gesture.FIST, conf_from(fingers + ("thumb",))
    else:
        gesture, conf = Gesture.NONE, 0.0

    return GestureReading(gesture, conf, index_tip, direction, extended)
