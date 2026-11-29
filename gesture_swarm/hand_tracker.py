"""Webcam hand tracking with MediaPipe's Hand Landmarker (Tasks API).

MediaPipe 1.x removed the old `mp.solutions.hands` API, so this uses
`mediapipe.tasks.python.vision.HandLandmarker` in VIDEO mode. The model file is
downloaded once into `models/`.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"


def ensure_model(path: Path = DEFAULT_MODEL, url: str = MODEL_URL) -> Path:
    """Download the hand landmarker model if it isn't there yet."""
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading hand model to {path} ...")
    try:
        urllib.request.urlretrieve(url, path)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Couldn't download the MediaPipe hand model ({exc}).\n"
            f"Download it manually from {url}\n"
            f"and save it as {path}"
        ) from exc
    return path


class HandTracker:
    def __init__(self, model_path: Optional[Path] = None, num_hands: int = 1, min_confidence: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        path = ensure_model(model_path or DEFAULT_MODEL)
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, frame_rgb: np.ndarray, timestamp_ms: int) -> Optional[np.ndarray]:
        """Return (21, 3) normalized landmarks for the first hand, or None."""
        ts = max(int(timestamp_ms), self._last_ts + 1)  # VIDEO mode needs increasing timestamps
        self._last_ts = ts
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        result = self._landmarker.detect_for_video(image, ts)
        if not result.hand_landmarks:
            return None
        return np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]], dtype=np.float32)

    def close(self) -> None:
        self._landmarker.close()
