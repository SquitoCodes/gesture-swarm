"""Swarm backends: something that flies N drones toward target positions.

- KinematicSwarm: point-mass drones with a speed limit. No physics, no extra
  dependencies. Used by the tests and for quick runs.
- PyBulletSwarm: Crazyflie 2.x quadrotors in gym-pybullet-drones, each with its
  own PID position controller. Real dynamics, optional 3D GUI.

Both expose the same small interface, so the rest of the code doesn't care
which one is running. A real-hardware backend (ESP32 drones or Crazyflies)
would implement the same interface.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class SwarmBackend(Protocol):
    n: int
    ctrl_dt: float

    def positions(self) -> np.ndarray: ...

    def step(self, targets: np.ndarray) -> None: ...

    def close(self) -> None: ...


def ground_line(n: int, spacing: float = 0.6, z: float = 0.05) -> np.ndarray:
    """Starting layout: drones sitting on the ground in a row along x."""
    xs = (np.arange(n) - (n - 1) / 2) * spacing
    return np.column_stack([xs, np.zeros(n), np.full(n, z)])


class KinematicSwarm:
    def __init__(self, initial_positions: np.ndarray, ctrl_hz: float = 48.0, gain: float = 2.5, max_speed: float = 1.0):
        self._pos = np.array(initial_positions, dtype=np.float64).copy()
        self.n = len(self._pos)
        self.ctrl_dt = 1.0 / ctrl_hz
        self.gain = gain
        self.max_speed = max_speed

    def positions(self) -> np.ndarray:
        return self._pos.copy()

    def step(self, targets: np.ndarray) -> None:
        vel = self.gain * (np.asarray(targets) - self._pos)
        speed = np.linalg.norm(vel, axis=1, keepdims=True)
        scale = np.minimum(1.0, self.max_speed / np.maximum(speed, 1e-9))
        self._pos += vel * scale * self.ctrl_dt

    def close(self) -> None:
        pass


class PyBulletSwarm:
    def __init__(self, initial_positions: np.ndarray, gui: bool = False, ctrl_hz: int = 48, sim_hz: int = 240):
        # Imported here so the rest of the package works without PyBullet installed
        from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
        from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
        from gym_pybullet_drones.utils.enums import DroneModel, Physics

        initial = np.array(initial_positions, dtype=np.float64)
        self.n = len(initial)
        self.env = CtrlAviary(
            drone_model=DroneModel.CF2X,
            num_drones=self.n,
            initial_xyzs=initial,
            physics=Physics.PYB,
            pyb_freq=sim_hz,
            ctrl_freq=ctrl_hz,
            gui=gui,
            obstacles=False,
            user_debug_gui=False,
        )
        self.ctrl = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(self.n)]
        self.ctrl_dt = float(self.env.CTRL_TIMESTEP)
        obs, _ = self.env.reset()
        self._obs = np.array(obs)
        self._action = np.zeros((self.n, 4))

    def positions(self) -> np.ndarray:
        return self._obs[:, 0:3].copy()

    def step(self, targets: np.ndarray) -> None:
        for j in range(self.n):
            self._action[j], _, _ = self.ctrl[j].computeControlFromState(
                control_timestep=self.ctrl_dt,
                state=self._obs[j],
                target_pos=np.asarray(targets[j], dtype=np.float64),
            )
        obs, *_ = self.env.step(self._action)
        self._obs = np.array(obs)

    def render(
        self,
        width: int = 480,
        height: int = 360,
        target: tuple[float, float, float] = (0.0, 0.0, 0.6),
        distance: float = 3.2,
        yaw: float = 0.0,
        pitch: float = -28.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render the scene off-screen (CPU, works headless).

        Returns (BGR image, 4x4 world-to-clip matrix) so callers can project
        3D points onto the image to draw markers.
        """
        import pybullet as p

        client = self.env.getPyBulletClient()
        view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=list(target), distance=distance, yaw=yaw, pitch=pitch, roll=0, upAxisIndex=2
        )
        proj = p.computeProjectionMatrixFOV(fov=55, aspect=width / height, nearVal=0.05, farVal=30.0)
        _, _, rgba, _, _ = p.getCameraImage(
            width, height, viewMatrix=view, projectionMatrix=proj,
            renderer=p.ER_TINY_RENDERER, physicsClientId=client,
        )
        rgb = np.reshape(np.asarray(rgba, dtype=np.uint8), (height, width, 4))[:, :, :3]
        world_to_clip = np.array(proj).reshape(4, 4).T @ np.array(view).reshape(4, 4).T
        return np.ascontiguousarray(rgb[:, :, ::-1]), world_to_clip

    def close(self) -> None:
        self.env.close()


def project_points(points: np.ndarray, world_to_clip: np.ndarray, width: int, height: int) -> np.ndarray:
    """Project world points (N, 3) to pixel coordinates (N, 2). Behind-camera points get NaN."""
    pts = np.column_stack([np.asarray(points, dtype=np.float64), np.ones(len(points))])
    clip = pts @ world_to_clip.T
    w = clip[:, 3:4]
    with np.errstate(divide="ignore", invalid="ignore"):
        ndc = clip[:, :3] / w
    px = np.column_stack([(ndc[:, 0] + 1) / 2 * width, (1 - ndc[:, 1]) / 2 * height])
    px[w[:, 0] <= 0] = np.nan
    return px


def make_swarm(backend: str, initial_positions: np.ndarray, gui: bool = False) -> SwarmBackend:
    if backend == "kinematic":
        return KinematicSwarm(initial_positions)
    if backend == "pybullet":
        return PyBulletSwarm(initial_positions, gui=gui)
    raise ValueError(f"unknown backend: {backend}")
