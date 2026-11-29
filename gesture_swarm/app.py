"""Run the gesture-controlled swarm.

    python -m gesture_swarm.app                       # webcam + PyBullet sim
    python -m gesture_swarm.app --backend kinematic   # webcam + lightweight sim
    python -m gesture_swarm.app --input keyboard      # no webcam: keys stand in for gestures

Keyboard mode keys (sticky until you press another):
    o  open palm (everyone hover)      t  thumbs up (take off)
    f  fist (land, hold 1 s)           v  peace (next formation)
    p  pinch (mouse picks the drone)   w a s d  point forward/left/back/right
    space  no gesture                  q / Esc  quit
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from .commands import Arena
from .gestures import Gesture, GestureReading, classify
from .hud import FollowCam, compose, draw_hand, draw_map, draw_sim_panel, draw_status
from .pipeline import SwarmPipeline
from .swarm import ground_line, make_swarm
from .synthetic import synthetic_hand

WINDOW = "gesture-swarm"
PANEL_W, PANEL_H = 640, 480
KEY_HELP = ("o hover   t takeoff   f land (hold)   v formation", "p pinch (mouse picks)   wasd point   space release   q quit")


class KeyboardInput:
    """Fake gestures from the keyboard. The mouse position is the pinch pointer."""

    _KEYS = {
        ord("o"): Gesture.OPEN_PALM,
        ord("t"): Gesture.THUMBS_UP,
        ord("f"): Gesture.FIST,
        ord("v"): Gesture.PEACE,
        ord("p"): Gesture.PINCH,
        ord(" "): Gesture.NONE,
    }
    _DIRS = {ord("w"): (0.0, -1.0), ord("s"): (0.0, 1.0), ord("a"): (-1.0, 0.0), ord("d"): (1.0, 0.0)}
    _ANGLES = {(0.0, -1.0): 0, (1.0, 0.0): 90, (0.0, 1.0): 180, (-1.0, 0.0): 270}

    def __init__(self, window: str, size: tuple[int, int]):
        self.size = size
        self.gesture = Gesture.NONE
        self.direction = (0.0, -1.0)
        self.pointer = (0.5, 0.5)
        cv2.setMouseCallback(window, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param) -> None:  # noqa: ARG002
        w, h = self.size
        self.pointer = (min(max(x / w, 0.0), 1.0), min(max(y / h, 0.0), 1.0))

    def handle_key(self, key: int) -> None:
        if key in self._KEYS:
            self.gesture = self._KEYS[key]
        elif key in self._DIRS:
            self.gesture = Gesture.POINT
            self.direction = self._DIRS[key]

    def reading(self) -> GestureReading | None:
        if self.gesture == Gesture.NONE:
            return None
        return GestureReading(self.gesture, 1.0, self.pointer, self.direction)

    def preview_hand(self) -> np.ndarray | None:
        """A drawn hand showing the current fake gesture, so you learn the shapes."""
        if self.gesture == Gesture.NONE:
            return None
        angle = self._ANGLES.get(self.direction, 0) if self.gesture == Gesture.POINT else 0
        return synthetic_hand(self.gesture, center=(0.14, 0.8), scale=0.3, angle_deg=angle)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Gesture-controlled drone swarm")
    ap.add_argument("--drones", type=int, default=4)
    ap.add_argument("--backend", choices=["pybullet", "kinematic"], default="pybullet")
    ap.add_argument("--input", choices=["camera", "keyboard"], default="camera")
    ap.add_argument("--camera", type=int, default=0, help="camera index")
    ap.add_argument("--pybullet-gui", action="store_true", help="also open PyBullet's own 3D window")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    arena = Arena()
    swarm = make_swarm(args.backend, ground_line(args.drones), gui=args.pybullet_gui)
    pipe = SwarmPipeline(swarm, arena)

    cv2.namedWindow(WINDOW)
    cap = tracker = keyboard = None
    if args.input == "camera":
        from .hand_tracker import HandTracker

        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            raise SystemExit(
                "Couldn't open the camera. On macOS, give your terminal (or Cursor/VS Code) "
                "camera access in System Settings > Privacy & Security > Camera, or try --input keyboard."
            )
        tracker = HandTracker()
    else:
        keyboard = KeyboardInput(WINDOW, (PANEL_W, PANEL_H))

    t0 = time.monotonic()
    last_frame = t0
    fps = 0.0
    frame_no = 0
    sim_panel = None
    follow_cam = FollowCam()
    try:
        while True:
            landmarks = None
            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.resize(cv2.flip(frame, 1), (PANEL_W, PANEL_H))
                captured = time.monotonic()
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                landmarks = tracker.detect(rgb, int((captured - t0) * 1000))
                reading = classify(landmarks) if landmarks is not None else None
            else:
                frame = np.full((PANEL_H, PANEL_W, 3), 32, np.uint8)
                captured = time.monotonic()
                reading = keyboard.reading()
                landmarks = keyboard.preview_hand()

            pipe.tick(reading, captured - t0, capture_time=captured if cap is not None else None)

            now = time.monotonic()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last_frame, 1e-3))
            last_frame = now
            latency = pipe.stats.latencies_ms[-1] if pipe.stats.latencies_ms else None

            if landmarks is not None:
                draw_hand(frame, landmarks)
            draw_status(frame, reading, pipe, latency, fps)
            draw_map(frame, pipe, reading, (PANEL_W - 200, 10), 190)
            if keyboard is not None:
                for k, line in enumerate(KEY_HELP):
                    cv2.putText(frame, line, (10, PANEL_H - 28 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

            # The 3D render is the slow part, so refresh it every other frame
            if sim_panel is None or frame_no % 2 == 0:
                sim_panel = draw_sim_panel(pipe, PANEL_W, PANEL_H, reading, cam=follow_cam)
            frame_no += 1

            cv2.imshow(WINDOW, compose(frame, sim_panel))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if keyboard is not None and key != 255:
                keyboard.handle_key(key)
    finally:
        if cap is not None:
            cap.release()
        if tracker is not None:
            tracker.close()
        swarm.close()
        cv2.destroyAllWindows()
        summary = pipe.stats.latency_summary()
        print(f"frames: {pipe.stats.frames}  commands: {pipe.stats.commands}")
        if summary:
            print("capture -> command latency: " + "  ".join(f"{k} {v:.1f}" for k, v in summary.items()))


if __name__ == "__main__":
    main()
