"""Render a scripted run to a GIF, no webcam or window needed (works headless).

    python scripts/scripted_demo.py                       # PyBullet backend
    python scripts/scripted_demo.py --backend kinematic
    python scripts/scripted_demo.py --out docs/demo_sim.gif --frames-dir /tmp/frames

Uses drawn (synthetic) hands, so it's a check of the grammar and the sim, not
of hand tracking. Record a real webcam run for the README demo.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gesture_swarm.gestures import Gesture, classify  # noqa: E402
from gesture_swarm.hud import FollowCam, compose, draw_hand, draw_map, draw_sim_panel, draw_status  # noqa: E402
from gesture_swarm.pipeline import SwarmPipeline  # noqa: E402
from gesture_swarm.swarm import ground_line, make_swarm  # noqa: E402
from gesture_swarm.synthetic import synthetic_hand  # noqa: E402

W, H = 640, 480

SCRIPT = [
    # (gesture, seconds, synthetic_hand kwargs, caption)
    (None, 1.0, {}, "drones on the ground"),
    (Gesture.THUMBS_UP, 0.8, {}, "thumbs up: everyone takes off"),
    (None, 1.8, {}, ""),
    (Gesture.PEACE, 0.6, {}, "peace: circle formation"),
    (None, 2.2, {}, ""),
    (Gesture.PINCH, 0.8, {"center": (0.2, 0.85)}, "pinch: select the nearest drone"),
    (Gesture.POINT, 1.6, {"angle_deg": 90}, "point: move only the selected drone"),
    (None, 1.0, {}, ""),
    (Gesture.OPEN_PALM, 0.5, {}, "open palm: everyone hovers, selection clears"),
    (Gesture.FIST, 1.3, {}, "fist (held 1 s): everyone lands"),
    (None, 2.2, {}, ""),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["pybullet", "kinematic"], default="pybullet")
    ap.add_argument("--drones", type=int, default=4)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--scale", type=float, default=0.6, help="GIF size relative to 1280x480")
    ap.add_argument("--out", default="docs/demo_sim.gif")
    ap.add_argument("--frames-dir", default=None, help="also save every frame as PNG here")
    args = ap.parse_args()

    pipe = SwarmPipeline(make_swarm(args.backend, ground_line(args.drones)))
    frames: list[Image.Image] = []
    render_ms: list[float] = []
    t, caption, n = 0.0, "", 0
    follow_cam = FollowCam()
    frames_dir = Path(args.frames_dir) if args.frames_dir else None
    if frames_dir:
        frames_dir.mkdir(parents=True, exist_ok=True)

    for gesture, seconds, hand_kw, text in SCRIPT:
        caption = text or caption
        for _ in range(int(seconds * args.fps)):
            hand = synthetic_hand(gesture, **hand_kw) if gesture is not None else None
            reading = classify(hand) if hand is not None else None
            pipe.tick(reading, t)
            t += 1 / args.fps

            cam = np.full((H, W, 3), 32, np.uint8)
            if hand is not None:
                draw_hand(cam, hand)
            draw_status(cam, reading, pipe, None, args.fps)
            draw_map(cam, pipe, reading, (W - 200, 10), 190)
            cv2.putText(cam, caption, (12, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 255, 200), 1, cv2.LINE_AA)
            start = time.perf_counter()
            sim = draw_sim_panel(pipe, W, H, reading, cam=follow_cam)
            render_ms.append((time.perf_counter() - start) * 1000)
            frame = compose(cam, sim)
            if frames_dir:
                cv2.imwrite(str(frames_dir / f"frame_{n:04d}.png"), frame)
            small = cv2.resize(frame, (int(frame.shape[1] * args.scale), int(frame.shape[0] * args.scale)), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            n += 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps), loop=0, optimize=True)
    pipe.swarm.close()
    print(f"wrote {out} ({len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB)")
    print(f"sim panel render: mean {np.mean(render_ms):.1f} ms, max {np.max(render_ms):.1f} ms")
    print("final altitudes:", np.round(pipe.positions()[:, 2], 2).tolist())
    print("commands:", [f"{c.kind.value}{'/' + c.formation if c.formation else ''}->{'all' if c.targets is None else c.targets}" for c in pipe.stats.log])


if __name__ == "__main__":
    main()
