import numpy as np
import pytest

from gesture_swarm.gestures import Gesture, classify
from gesture_swarm.synthetic import synthetic_hand

ALL = [Gesture.OPEN_PALM, Gesture.FIST, Gesture.POINT, Gesture.PEACE, Gesture.THUMBS_UP, Gesture.PINCH]


@pytest.mark.parametrize("gesture", ALL)
def test_each_synthetic_gesture_is_recognized(gesture):
    reading = classify(synthetic_hand(gesture))
    assert reading.gesture == gesture
    assert reading.confidence >= 0.4


@pytest.mark.parametrize("gesture", ALL)
@pytest.mark.parametrize("angle", [0, 45, 90, 180, 270])
@pytest.mark.parametrize("scale", [0.15, 0.35, 0.6])
def test_rotation_and_scale_dont_matter(gesture, angle, scale):
    hand = synthetic_hand(gesture, center=(0.5, 0.5), scale=scale, angle_deg=angle)
    assert classify(hand).gesture == gesture


def test_unknown_shape_is_none():
    assert classify(synthetic_hand(Gesture.NONE)).gesture == Gesture.NONE


def test_fist_with_thumb_on_index_is_not_a_pinch():
    # In a fist the thumb tip sits near the curled index tip; that must stay a fist
    reading = classify(synthetic_hand(Gesture.FIST))
    assert reading.gesture == Gesture.FIST


def test_point_direction_follows_the_finger():
    up = classify(synthetic_hand(Gesture.POINT, angle_deg=0))
    right = classify(synthetic_hand(Gesture.POINT, angle_deg=90))
    assert up.direction[1] < -0.9  # image y points down, so "up" is negative
    assert right.direction[0] > 0.9


def test_pinch_pointer_is_between_thumb_and_index():
    hand = synthetic_hand(Gesture.PINCH, center=(0.3, 0.7))
    reading = classify(hand)
    expected = (hand[4, :2] + hand[8, :2]) / 2
    assert np.allclose(reading.pointer, expected)


def test_wrong_landmark_count_raises():
    with pytest.raises(ValueError):
        classify(np.zeros((20, 3)))
