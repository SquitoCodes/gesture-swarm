from gesture_swarm.gestures import Gesture, GestureReading
from gesture_swarm.grammar import CommandKind, GestureGrammar, GrammarConfig

DT = 1 / 30


def r(gesture, conf=1.0, pointer=(0.5, 0.5), direction=(0.0, -1.0)):
    return GestureReading(gesture, conf, pointer, direction)


def run(grammar, gesture, seconds, start, **kw):
    """Feed the same reading for `seconds` at 30 fps. Returns (commands, end_time)."""
    out, t = [], start
    for _ in range(int(round(seconds / DT))):
        reading = None if gesture is None else r(gesture, **kw)
        out += grammar.update(reading, t)
        t += DT
    return out, t


def kinds(cmds):
    return [c.kind for c in cmds]


def test_one_frame_does_nothing():
    g = GestureGrammar()
    assert g.update(r(Gesture.THUMBS_UP), 0.0) == []


def test_thumbs_up_takes_off_everyone_once():
    g = GestureGrammar()
    cmds, _ = run(g, Gesture.THUMBS_UP, 1.0, 0.0)
    assert kinds(cmds) == [CommandKind.TAKEOFF]
    assert cmds[0].targets is None


def test_fist_needs_a_long_hold():
    g = GestureGrammar()
    cmds, t = run(g, Gesture.FIST, 0.5, 0.0)
    assert cmds == []
    cmds, _ = run(g, Gesture.FIST, 0.6, t)
    assert kinds(cmds) == [CommandKind.LAND]


def test_open_palm_is_fast_and_fires_once():
    g = GestureGrammar()
    cmds, _ = run(g, Gesture.OPEN_PALM, 0.15, 0.0)
    assert kinds(cmds) == [CommandKind.HOVER]
    more, _ = run(g, Gesture.OPEN_PALM, 1.0, 0.15)
    assert more == []


def test_low_confidence_is_ignored():
    g = GestureGrammar()
    cmds, _ = run(g, Gesture.THUMBS_UP, 1.0, 0.0, conf=0.2)
    assert cmds == []


def test_pinch_selects_then_command_goes_to_that_drone():
    g = GestureGrammar(select_fn=lambda pointer: 2)
    cmds, t = run(g, Gesture.PINCH, 0.5, 0.0)
    assert kinds(cmds) == [CommandKind.SELECT]
    assert cmds[0].targets == (2,)
    _, t = run(g, None, 0.3, t)
    cmds, _ = run(g, Gesture.THUMBS_UP, 0.5, t)
    assert kinds(cmds) == [CommandKind.TAKEOFF]
    assert cmds[0].targets == (2,)


def test_selection_times_out_back_to_everyone():
    g = GestureGrammar(GrammarConfig(select_timeout_s=3.0), select_fn=lambda pointer: 1)
    _, t = run(g, Gesture.PINCH, 0.5, 0.0)
    cmds, t = run(g, None, 3.5, t)
    assert CommandKind.CLEAR in kinds(cmds)
    assert g.selection is None
    cmds, _ = run(g, Gesture.THUMBS_UP, 0.5, t)
    assert cmds[0].targets is None


def test_open_palm_clears_selection():
    g = GestureGrammar(select_fn=lambda pointer: 0)
    _, t = run(g, Gesture.PINCH, 0.5, 0.0)
    cmds, _ = run(g, Gesture.OPEN_PALM, 0.3, t)
    assert kinds(cmds) == [CommandKind.HOVER, CommandKind.CLEAR]
    assert cmds[0].targets is None
    assert g.selection is None


def test_point_moves_continuously_in_world_frame():
    g = GestureGrammar()
    # finger pointing up in the image = forward (+y) in the world
    cmds, _ = run(g, Gesture.POINT, 1.0, 0.0, direction=(0.0, -1.0))
    moves = [c for c in cmds if c.kind == CommandKind.MOVE]
    assert len(moves) > 15
    assert moves[0].direction == (0.0, 1.0)


def test_pointing_keeps_the_selection_alive():
    g = GestureGrammar(GrammarConfig(select_timeout_s=1.0), select_fn=lambda pointer: 3)
    _, t = run(g, Gesture.PINCH, 0.5, 0.0)
    cmds, _ = run(g, Gesture.POINT, 3.0, t)
    assert g.selection == (3,)
    assert all(c.targets == (3,) for c in cmds if c.kind == CommandKind.MOVE)


def test_peace_cycles_through_formations():
    g = GestureGrammar(GrammarConfig(formations=("circle", "line")))
    first, t = run(g, Gesture.PEACE, 0.5, 0.0)
    _, t = run(g, None, 0.2, t)
    second, _ = run(g, Gesture.PEACE, 0.5, t)
    assert [c.formation for c in first + second] == ["circle", "line"]
