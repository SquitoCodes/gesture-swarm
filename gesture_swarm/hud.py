"""Drawing: hand overlay, status text, top-down map, and the 3D sim panel."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .gestures import HAND_CONNECTIONS, Gesture, GestureReading
from .grammar import CommandKind
from .pipeline import SwarmPipeline
from .swarm import project_points

# BGR, one per drone id (cycles after 8)
DRONE_COLORS = [
    (245, 135, 66), (66, 166, 245), (120, 200, 80), (200, 80, 220),
    (220, 220, 80), (80, 200, 200), (255, 150, 150), (150, 150, 255),
]
AIRBORNE_Z = 0.2


def color_for(i: int) -> tuple[int, int, int]:
    return DRONE_COLORS[i % len(DRONE_COLORS)]


def _text(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.55, color=(255, 255, 255), thick: int = 1) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_hand(frame: np.ndarray, landmarks: np.ndarray, color=(80, 255, 170)) -> None:
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y in np.asarray(landmarks)[:, :2]]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 3, (255, 255, 255), -1, cv2.LINE_AA)


def describe_command(pipe: SwarmPipeline) -> str:
    cmd = pipe.stats.last_command
    if cmd is None:
        return "-"
    who = "all" if cmd.targets is None else ",".join(str(i) for i in cmd.targets)
    extra = f" {cmd.formation}" if cmd.kind == CommandKind.FORMATION else ""
    return f"{cmd.kind.value}{extra} -> {who}"


def draw_status(frame: np.ndarray, reading: Optional[GestureReading], pipe: SwarmPipeline, latency_ms: Optional[float], fps: float) -> None:
    gesture = reading.gesture.value if reading is not None else Gesture.NONE.value
    conf = f" ({reading.confidence:.2f})" if reading is not None else ""
    sel = pipe.grammar.selection
    who = "ALL" if sel is None else "drone " + ",".join(str(i) for i in sel)
    lines = [
        f"gesture: {gesture}{conf}",
        f"commanding: {who}",
        f"last: {describe_command(pipe)}",
        f"latency: {latency_ms:.0f} ms   fps: {fps:.0f}" if latency_ms is not None else f"fps: {fps:.0f}",
    ]
    for k, line in enumerate(lines):
        _text(frame, line, (12, 26 + 24 * k), color=(255, 255, 255) if k else (120, 255, 200))


def draw_map(panel: np.ndarray, pipe: SwarmPipeline, reading: Optional[GestureReading], origin: tuple[int, int], size: int) -> None:
    """Top-down view of the arena at `origin` (top-left px) with side `size` px."""
    arena = pipe.arena
    x0, y0 = origin
    roi = panel[y0:y0 + size, x0:x0 + size]
    roi[:] = (roi * 0.35).astype(np.uint8)
    cv2.rectangle(panel, (x0, y0), (x0 + size, y0 + size), (200, 200, 200), 1)

    def to_px(x: float, y: float) -> tuple[int, int]:
        u = (x - arena.x[0]) / (arena.x[1] - arena.x[0])
        v = (arena.y[1] - y) / (arena.y[1] - arena.y[0])
        return int(x0 + u * size), int(y0 + v * size)

    for gx in range(int(np.ceil(arena.x[0])), int(np.floor(arena.x[1])) + 1):
        cv2.line(panel, to_px(gx, arena.y[0]), to_px(gx, arena.y[1]), (70, 70, 70), 1)
    for gy in range(int(np.ceil(arena.y[0])), int(np.floor(arena.y[1])) + 1):
        cv2.line(panel, to_px(arena.x[0], gy), to_px(arena.x[1], gy), (70, 70, 70), 1)

    positions = pipe.positions()
    targets = pipe.commander.targets
    selected = set(pipe.grammar.selection or ())
    r = max(5, size // 32)
    for i, (pos, tgt) in enumerate(zip(positions, targets)):
        c = color_for(i)
        tp = to_px(tgt[0], tgt[1])
        cv2.drawMarker(panel, tp, c, cv2.MARKER_TILTED_CROSS, r + 2, 1, cv2.LINE_AA)
        pp = to_px(pos[0], pos[1])
        if pos[2] > AIRBORNE_Z:
            cv2.circle(panel, pp, r, c, -1, cv2.LINE_AA)
        else:
            cv2.circle(panel, pp, r, c, 2, cv2.LINE_AA)
        if i in selected:
            cv2.circle(panel, pp, r + 5, (255, 255, 255), 2, cv2.LINE_AA)
        _text(panel, str(i), (pp[0] + r + 2, pp[1] - r), scale=0.4)

    if reading is not None and reading.gesture == Gesture.PINCH:
        wx, wy = arena.to_world(reading.pointer)
        cv2.drawMarker(panel, to_px(wx, wy), (255, 255, 255), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)
    _text(panel, "top-down", (x0 + 6, y0 + 16), scale=0.45)


class FollowCam:
    """Keeps the 3D camera pointed at the swarm, smoothly, zooming out as it spreads."""

    def __init__(self, smoothing: float = 0.15):
        self.smoothing = smoothing
        self.target: Optional[np.ndarray] = None
        self.distance: Optional[float] = None

    def update(self, positions: np.ndarray) -> tuple[tuple[float, float, float], float]:
        center = positions.mean(axis=0)
        goal_target = np.array([center[0], center[1], max(0.35, min(center[2], 1.2))])
        spread = float(np.max(np.linalg.norm(positions[:, :2] - center[:2], axis=1))) if len(positions) else 0.0
        goal_distance = float(np.clip(1.4 + 1.3 * spread, 1.6, 5.0))
        if self.target is None:
            self.target, self.distance = goal_target, goal_distance
        else:
            a = self.smoothing
            self.target = (1 - a) * self.target + a * goal_target
            self.distance = (1 - a) * self.distance + a * goal_distance
        return (float(self.target[0]), float(self.target[1]), float(self.target[2])), float(self.distance)


def draw_sim_panel(
    pipe: SwarmPipeline,
    width: int,
    height: int,
    reading: Optional[GestureReading],
    cam: Optional[FollowCam] = None,
    render_scale: float = 0.75,
) -> np.ndarray:
    """3D render for the PyBullet backend, or a big top-down map otherwise."""
    swarm = pipe.swarm
    if hasattr(swarm, "render"):
        rw, rh = int(width * render_scale), int(height * render_scale)
        positions, targets = pipe.positions(), pipe.commander.targets
        target, distance = (cam or FollowCam()).update(positions)
        img, world_to_clip = swarm.render(rw, rh, target=target, distance=distance, pitch=-24.0)
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
        px = project_points(positions, world_to_clip, width, height)
        tx = project_points(targets, world_to_clip, width, height)
        selected = set(pipe.grammar.selection or ())
        for i in range(len(positions)):
            if np.isnan(px[i]).any():
                continue
            p, c = (int(px[i, 0]), int(px[i, 1])), color_for(i)
            if not np.isnan(tx[i]).any():
                t = (int(tx[i, 0]), int(tx[i, 1]))
                cv2.line(img, p, t, c, 1, cv2.LINE_AA)
                cv2.drawMarker(img, t, c, cv2.MARKER_TILTED_CROSS, 12, 2, cv2.LINE_AA)
            cv2.circle(img, p, 13, c, 2, cv2.LINE_AA)
            if i in selected:
                cv2.circle(img, p, 20, (255, 255, 255), 2, cv2.LINE_AA)
            _text(img, str(i), (p[0] + 15, p[1] - 10), scale=0.5)
        _text(img, "PyBullet sim (Crazyflie 2.x)", (10, height - 12), scale=0.45)
        return img

    panel = np.full((height, width, 3), 25, np.uint8)
    size = min(width, height) - 20
    draw_map(panel, pipe, reading, ((width - size) // 2, (height - size) // 2), size)
    return panel


def compose(camera_panel: np.ndarray, sim_panel: np.ndarray) -> np.ndarray:
    """Put the camera view and sim view side by side at the same height."""
    h = camera_panel.shape[0]
    if sim_panel.shape[0] != h:
        scale = h / sim_panel.shape[0]
        sim_panel = cv2.resize(sim_panel, (int(sim_panel.shape[1] * scale), h))
    return np.hstack([camera_panel, sim_panel])
