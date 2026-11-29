"""Turn grammar commands into target positions for each drone.

The commander owns one target position per drone. Commands edit targets; the
swarm backend's controllers do the actual flying. After every edit the targets
are clamped to the arena and pushed apart so no two airborne drones are asked
to share the same spot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .grammar import Command, CommandKind


@dataclass(frozen=True)
class Arena:
    """Flight volume in meters. x right, y forward, z up."""

    x: tuple[float, float] = (-2.0, 2.0)
    y: tuple[float, float] = (-2.0, 2.0)
    z: tuple[float, float] = (0.0, 2.5)

    def clamp(self, p: np.ndarray) -> np.ndarray:
        lo = np.array([self.x[0], self.y[0], self.z[0]])
        hi = np.array([self.x[1], self.y[1], self.z[1]])
        return np.clip(p, lo, hi)

    def to_world(self, pointer: tuple[float, float]) -> tuple[float, float]:
        """Map a normalized image point to arena x, y (image top = far side)."""
        u, v = pointer
        wx = self.x[0] + u * (self.x[1] - self.x[0])
        wy = self.y[1] - v * (self.y[1] - self.y[0])
        return float(wx), float(wy)


@dataclass(frozen=True)
class CommanderConfig:
    takeoff_alt: float = 1.0
    land_alt: float = 0.05
    move_speed: float = 0.6       # m/s while pointing
    spacing: float = 0.6          # m between neighbors in a formation
    min_separation: float = 0.35  # m, enforced between airborne targets
    airborne_z: float = 0.2       # above this a drone counts as flying


def formation_positions(name: str, count: int, center: tuple[float, float], spacing: float) -> np.ndarray:
    """XY positions for `count` drones in a named formation around `center`."""
    cx, cy = center
    if count <= 0:
        return np.zeros((0, 2))
    if name == "line":
        offsets = (np.arange(count) - (count - 1) / 2) * spacing
        return np.column_stack([cx + offsets, np.full(count, cy)])
    if name == "circle":
        if count == 1:
            return np.array([[cx, cy]])
        radius = spacing / (2 * math.sin(math.pi / count))
        angles = np.pi / 2 + 2 * np.pi * np.arange(count) / count
        return np.column_stack([cx + radius * np.cos(angles), cy + radius * np.sin(angles)])
    raise ValueError(f"unknown formation: {name}")


class SwarmCommander:
    def __init__(self, initial_positions: np.ndarray, arena: Arena = Arena(), config: CommanderConfig = CommanderConfig()):
        self.arena = arena
        self.config = config
        self.targets = np.array(initial_positions, dtype=np.float64).copy()
        self.n = len(self.targets)

    def _ids(self, cmd: Command) -> list[int]:
        if cmd.targets is None:
            return list(range(self.n))
        return [i for i in cmd.targets if 0 <= i < self.n]

    def apply(self, cmd: Command, positions: np.ndarray, dt: float) -> None:
        """Apply one command. `positions` are the drones' current positions."""
        ids = self._ids(cmd)
        cfg = self.config
        if not ids:
            return

        if cmd.kind == CommandKind.HOVER:
            self.targets[ids] = positions[ids]
        elif cmd.kind == CommandKind.TAKEOFF:
            self.targets[ids, :2] = positions[ids, :2]
            self.targets[ids, 2] = cfg.takeoff_alt
        elif cmd.kind == CommandKind.LAND:
            self.targets[ids, :2] = positions[ids, :2]
            self.targets[ids, 2] = cfg.land_alt
        elif cmd.kind == CommandKind.MOVE:
            step = cfg.move_speed * max(dt, 0.0) * np.array(cmd.direction, dtype=np.float64)
            self.targets[ids, :2] += step
        elif cmd.kind == CommandKind.FORMATION:
            center = self.targets[ids, :2].mean(axis=0)
            alt = self.targets[ids, 2].mean()
            if alt < cfg.airborne_z:
                alt = cfg.takeoff_alt
            self.targets[ids, :2] = formation_positions(cmd.formation, len(ids), (center[0], center[1]), cfg.spacing)
            self.targets[ids, 2] = alt
        else:  # SELECT / CLEAR only change who is targeted
            return

        self.targets = np.array([self.arena.clamp(p) for p in self.targets])
        self._separate(moving=set(ids))

    def _separate(self, moving: set[int], iterations: int = 8) -> None:
        """Push airborne targets apart until they're at least min_separation apart.

        When one drone is being moved, the others make room for it instead of
        the moving drone being pushed back.
        """
        cfg = self.config
        for _ in range(iterations):
            clean = True
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    if self.targets[i, 2] < cfg.airborne_z or self.targets[j, 2] < cfg.airborne_z:
                        continue
                    delta = self.targets[j, :2] - self.targets[i, :2]
                    d = float(np.linalg.norm(delta))
                    if d >= cfg.min_separation:
                        continue
                    clean = False
                    u = delta / d if d > 1e-9 else np.array([1.0, 0.0])
                    push = cfg.min_separation - d
                    i_moving, j_moving = i in moving, j in moving
                    if i_moving and not j_moving:
                        self.targets[j, :2] += u * push
                    elif j_moving and not i_moving:
                        self.targets[i, :2] -= u * push
                    else:
                        self.targets[i, :2] -= u * push / 2
                        self.targets[j, :2] += u * push / 2
            self.targets = np.array([self.arena.clamp(p) for p in self.targets])
            if clean:
                return

    def nearest(self, xy: tuple[float, float], positions: np.ndarray) -> int:
        d = np.linalg.norm(positions[:, :2] - np.array(xy), axis=1)
        return int(np.argmin(d))
