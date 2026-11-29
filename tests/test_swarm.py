import numpy as np
import pytest

from gesture_swarm.gestures import Gesture, classify
from gesture_swarm.pipeline import SwarmPipeline
from gesture_swarm.swarm import KinematicSwarm, ground_line
from gesture_swarm.synthetic import synthetic_hand

FPS = 30


def play(pipe, script, t=0.0):
    """script: list of (gesture or None, seconds, kwargs for synthetic_hand)."""
    for gesture, seconds, hand_kw in script:
        for _ in range(int(seconds * FPS)):
            reading = None if gesture is None else classify(synthetic_hand(gesture, **hand_kw))
            pipe.tick(reading, t)
            t += 1 / FPS
    return t


def test_kinematic_swarm_reaches_targets():
    s = KinematicSwarm(ground_line(3))
    target = ground_line(3)
    target[:, 2] = 1.0
    for _ in range(3 * 48):
        s.step(target)
    assert np.allclose(s.positions(), target, atol=0.02)


def test_full_chain_with_synthetic_hands():
    pipe = SwarmPipeline(KinematicSwarm(ground_line(4)))
    # pinch at the left edge of the image so the nearest drone is drone 0
    t = play(pipe, [
        (Gesture.THUMBS_UP, 0.6, {}),
        (None, 2.5, {}),
        (Gesture.PINCH, 0.5, {"center": (0.05, 0.75)}),
        (Gesture.POINT, 1.0, {"angle_deg": 0}),  # point "up" = forward
        (None, 1.5, {}),
    ])
    pos = pipe.positions()
    assert (pos[:, 2] > 0.8).all(), "everyone took off"
    assert pipe.grammar.selection == (0,)
    assert pos[0, 1] > 0.35, "drone 0 flew forward"
    assert np.allclose(pos[1:, 1], 0.0, atol=0.05), "the others stayed put"

    play(pipe, [(Gesture.OPEN_PALM, 0.3, {}), (Gesture.FIST, 1.2, {}), (None, 3.0, {})], t)
    assert pipe.grammar.selection is None
    assert (pipe.positions()[:, 2] < 0.15).all(), "everyone landed"


def test_pybullet_swarm_takes_off():
    pytest.importorskip("gym_pybullet_drones")
    from gesture_swarm.swarm import PyBulletSwarm

    s = PyBulletSwarm(ground_line(2, z=0.1))
    target = ground_line(2, z=1.0)
    for _ in range(int(4 / s.ctrl_dt)):
        s.step(target)
    assert np.allclose(s.positions()[:, 2], 1.0, atol=0.1)
    img, _ = s.render(160, 120)
    assert img.shape == (120, 160, 3)
    s.close()
