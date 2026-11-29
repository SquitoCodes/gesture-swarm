import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from gesture_swarm.gestures import Gesture, classify  # noqa: E402
from gesture_swarm.hud import FollowCam, compose, draw_hand, draw_map, draw_sim_panel, draw_status  # noqa: E402
from gesture_swarm.pipeline import SwarmPipeline  # noqa: E402
from gesture_swarm.swarm import KinematicSwarm, ground_line  # noqa: E402
from gesture_swarm.synthetic import synthetic_hand  # noqa: E402


def test_hud_draws_without_errors():
    pipe = SwarmPipeline(KinematicSwarm(ground_line(4)))
    hand = synthetic_hand(Gesture.PINCH)
    reading = classify(hand)
    pipe.tick(reading, 0.0)
    frame = np.zeros((480, 640, 3), np.uint8)
    draw_hand(frame, hand)
    draw_status(frame, reading, pipe, 12.3, 30.0)
    draw_map(frame, pipe, reading, (440, 10), 190)
    sim = draw_sim_panel(pipe, 640, 480, reading, cam=FollowCam())
    out = compose(frame, sim)
    assert out.shape == (480, 1280, 3)
    assert frame.any()
