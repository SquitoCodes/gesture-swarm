"""Gesture grammar: pick WHO (a selection), then say WHAT (a command).

The grammar turns a noisy, per-frame stream of gesture readings into a few
discrete commands. The rules:

- A gesture only counts after it has been held for `hold_s` (debounce), so the
  junk frames between two gestures never fire anything.
- OPEN_PALM is the override. Everyone hovers and the selection clears, from
  any state, with a shorter debounce than everything else.
- PINCH selects the drone nearest the pinch point. Commands after that go only
  to the selected drone, until the selection times out or you show a palm.
- FIST lands, but only after being held for `land_hold_s`.
- POINT is continuous: it emits MOVE every frame while you keep pointing.
- Readings under `min_confidence` count as no gesture.

Directions come out in world coordinates: x right, y forward (image up).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional

from .gestures import Gesture, GestureReading


class CommandKind(str, Enum):
    HOVER = "hover"
    TAKEOFF = "takeoff"
    LAND = "land"
    MOVE = "move"
    FORMATION = "formation"
    SELECT = "select"
    CLEAR = "clear"


@dataclass(frozen=True)
class Command:
    kind: CommandKind
    # Drone ids the command applies to. None means every drone.
    targets: Optional[tuple[int, ...]] = None
    # World-frame unit vector (x right, y forward), MOVE only
    direction: tuple[float, float] = (0.0, 0.0)
    # Formation name, FORMATION only
    formation: str = ""
    # Time the command was emitted (seconds, same clock as update())
    t: float = 0.0


@dataclass(frozen=True)
class GrammarConfig:
    min_confidence: float = 0.4
    hold_s: float = 0.25
    override_hold_s: float = 0.10
    land_hold_s: float = 1.0
    select_timeout_s: float = 3.0
    formations: tuple[str, ...] = ("circle", "line")


SelectFn = Callable[[tuple[float, float]], int]


@dataclass
class GrammarState:
    candidate: Gesture = Gesture.NONE
    candidate_since: float = 0.0
    fired: bool = False
    selection: Optional[tuple[int, ...]] = None
    last_activity: float = 0.0
    formation_index: int = 0
    history: list[Command] = field(default_factory=list)


class GestureGrammar:
    def __init__(self, config: GrammarConfig = GrammarConfig(), select_fn: Optional[SelectFn] = None):
        self.config = config
        self.select_fn = select_fn
        self.state = GrammarState()

    @property
    def selection(self) -> Optional[tuple[int, ...]]:
        return self.state.selection

    @property
    def active_gesture(self) -> Gesture:
        return self.state.candidate

    def reset(self) -> None:
        self.state = GrammarState()

    def _hold_needed(self, gesture: Gesture) -> float:
        if gesture == Gesture.OPEN_PALM:
            return self.config.override_hold_s
        if gesture == Gesture.FIST:
            return self.config.land_hold_s
        return self.config.hold_s

    def _emit(self, out: list[Command], kind: CommandKind, t: float, **kwargs) -> None:
        cmd = Command(kind=kind, targets=kwargs.pop("targets", self.state.selection), t=t, **kwargs)
        out.append(cmd)
        self.state.history.append(cmd)
        if kind not in (CommandKind.CLEAR,):
            self.state.last_activity = t

    def update(self, reading: Optional[GestureReading], t: float) -> list[Command]:
        """Feed one frame. Returns the commands this frame produced (often none)."""
        s, cfg = self.state, self.config
        out: list[Command] = []

        gesture = Gesture.NONE
        if reading is not None and reading.confidence >= cfg.min_confidence:
            gesture = reading.gesture

        if gesture != s.candidate:
            s.candidate = gesture
            s.candidate_since = t
            s.fired = False

        held = t - s.candidate_since
        stable = gesture != Gesture.NONE and held >= self._hold_needed(gesture)

        if stable and reading is not None:
            if gesture == Gesture.OPEN_PALM:
                if not s.fired:
                    self._emit(out, CommandKind.HOVER, t, targets=None)
                    if s.selection is not None:
                        s.selection = None
                        self._emit(out, CommandKind.CLEAR, t, targets=None)
                    s.fired = True

            elif gesture == Gesture.PINCH:
                if self.select_fn is not None:
                    chosen = (int(self.select_fn(reading.pointer)),)
                    if chosen != s.selection:
                        s.selection = chosen
                        self._emit(out, CommandKind.SELECT, t, targets=chosen)
                    s.last_activity = t
                s.fired = True

            elif gesture == Gesture.POINT:
                dx, dy = reading.direction
                self._emit(out, CommandKind.MOVE, t, direction=(dx, -dy))
                s.fired = True

            elif not s.fired:
                if gesture == Gesture.THUMBS_UP:
                    self._emit(out, CommandKind.TAKEOFF, t)
                elif gesture == Gesture.FIST:
                    self._emit(out, CommandKind.LAND, t)
                elif gesture == Gesture.PEACE:
                    name = cfg.formations[s.formation_index % len(cfg.formations)]
                    s.formation_index += 1
                    self._emit(out, CommandKind.FORMATION, t, formation=name)
                s.fired = True

        # Selection expires when nothing has been commanded for a while
        if s.selection is not None and gesture != Gesture.PINCH and t - s.last_activity > cfg.select_timeout_s:
            s.selection = None
            self._emit(out, CommandKind.CLEAR, t, targets=None)

        return out
