import numpy as np
import pytest

from gesture_swarm.commands import Arena, CommanderConfig, SwarmCommander, formation_positions
from gesture_swarm.grammar import Command, CommandKind
from gesture_swarm.swarm import ground_line


def airborne(n, alt=1.0):
    pos = ground_line(n)
    pos[:, 2] = alt
    return pos


def test_takeoff_and_land_change_altitude_only():
    pos = ground_line(3)
    c = SwarmCommander(pos)
    c.apply(Command(CommandKind.TAKEOFF), pos, 0.0)
    assert np.allclose(c.targets[:, 2], 1.0)
    assert np.allclose(c.targets[:, :2], pos[:, :2])
    c.apply(Command(CommandKind.LAND, targets=(1,)), c.targets, 0.0)
    assert c.targets[1, 2] == pytest.approx(0.05)
    assert c.targets[0, 2] == pytest.approx(1.0)


def test_move_only_touches_selected_drone():
    pos = airborne(3)
    c = SwarmCommander(pos)
    c.apply(Command(CommandKind.MOVE, targets=(0,), direction=(0.0, 1.0)), pos, 0.5)
    assert c.targets[0, 1] == pytest.approx(0.3)  # 0.6 m/s * 0.5 s
    assert np.allclose(c.targets[1:], pos[1:])


def test_move_is_clamped_to_arena():
    pos = airborne(1)
    c = SwarmCommander(pos, Arena(x=(-1, 1), y=(-1, 1)))
    c.apply(Command(CommandKind.MOVE, direction=(1.0, 0.0)), pos, 100.0)
    assert c.targets[0, 0] == pytest.approx(1.0)


def test_hover_freezes_at_current_positions():
    pos = airborne(2)
    c = SwarmCommander(pos)
    c.targets[:, 0] += 1.0
    c.apply(Command(CommandKind.HOVER), pos, 0.0)
    assert np.allclose(c.targets, pos)


def test_line_and_circle_spacing():
    line = formation_positions("line", 4, (0.0, 0.0), 0.6)
    assert np.allclose(np.diff(line[:, 0]), 0.6)
    assert np.allclose(line.mean(axis=0), 0.0)
    circle = formation_positions("circle", 5, (1.0, -1.0), 0.6)
    neighbors = np.linalg.norm(circle - np.roll(circle, 1, axis=0), axis=1)
    assert np.allclose(neighbors, 0.6)
    assert np.allclose(circle.mean(axis=0), (1.0, -1.0))


def test_formation_lifts_grounded_drones_to_takeoff_altitude():
    pos = ground_line(4)
    c = SwarmCommander(pos)
    c.apply(Command(CommandKind.FORMATION, formation="circle"), pos, 0.0)
    assert np.allclose(c.targets[:, 2], 1.0)


def test_airborne_targets_are_pushed_apart():
    pos = np.array([[0.0, 0.0, 1.0], [0.05, 0.0, 1.0], [2.0, 2.0, 1.0]])
    c = SwarmCommander(pos, config=CommanderConfig(min_separation=0.35))
    c.apply(Command(CommandKind.MOVE, targets=(0,), direction=(1.0, 0.0)), pos, 0.0)
    d = np.linalg.norm(c.targets[0, :2] - c.targets[1, :2])
    assert d >= 0.35 - 1e-6
    # the moving drone keeps its spot; the other one makes room
    assert c.targets[0, 0] == pytest.approx(0.0)


def test_grounded_drones_are_not_separated():
    pos = np.array([[0.0, 0.0, 0.05], [0.05, 0.0, 0.05]])
    c = SwarmCommander(pos)
    c.apply(Command(CommandKind.HOVER), pos, 0.0)
    assert np.allclose(c.targets, pos)


def test_nearest_and_pointer_mapping():
    arena = Arena(x=(-2, 2), y=(-2, 2))
    assert arena.to_world((0.0, 0.0)) == (-2.0, 2.0)  # image top-left = far left
    assert arena.to_world((1.0, 1.0)) == (2.0, -2.0)
    c = SwarmCommander(ground_line(4))
    assert c.nearest((10.0, 0.0), ground_line(4)) == 3
