"""The core loop with no camera or window: readings in, a flying swarm out.

Keeping this free of OpenCV and MediaPipe means the whole gesture -> command ->
flight chain can be tested with scripted gestures.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .commands import Arena, CommanderConfig, SwarmCommander
from .gestures import GestureReading
from .grammar import Command, GestureGrammar, GrammarConfig
from .swarm import SwarmBackend


@dataclass
class PipelineStats:
    frames: int = 0
    commands: int = 0
    last_command: Optional[Command] = None
    log: list[Command] = field(default_factory=list)
    # Milliseconds from frame capture to commands applied, one per frame
    latencies_ms: list[float] = field(default_factory=list)

    def latency_summary(self) -> dict[str, float]:
        if not self.latencies_ms:
            return {}
        arr = np.array(self.latencies_ms)
        return {"mean_ms": float(arr.mean()), "p95_ms": float(np.percentile(arr, 95)), "max_ms": float(arr.max())}


class SwarmPipeline:
    def __init__(
        self,
        swarm: SwarmBackend,
        arena: Arena = Arena(),
        grammar_config: GrammarConfig = GrammarConfig(),
        commander_config: CommanderConfig = CommanderConfig(),
    ):
        self.swarm = swarm
        self.arena = arena
        self.commander = SwarmCommander(swarm.positions(), arena, commander_config)
        self.grammar = GestureGrammar(grammar_config, select_fn=self._select)
        self.stats = PipelineStats()
        self._last_t: Optional[float] = None
        self._sim_debt = 0.0

    def _select(self, pointer: tuple[float, float]) -> int:
        return self.commander.nearest(self.arena.to_world(pointer), self.swarm.positions())

    def tick(self, reading: Optional[GestureReading], t: float, capture_time: Optional[float] = None) -> list[Command]:
        """Process one frame at time `t` (seconds) and advance the sim to `t`.

        `capture_time` is the time.monotonic() value when the camera frame was
        grabbed. If given, capture-to-command latency is recorded.
        """
        dt = 0.0 if self._last_t is None else max(t - self._last_t, 0.0)
        self._last_t = t
        self.stats.frames += 1

        commands = self.grammar.update(reading, t)
        positions = self.swarm.positions()
        for cmd in commands:
            self.commander.apply(cmd, positions, dt)
        if commands:
            self.stats.commands += len(commands)
            self.stats.last_command = commands[-1]
            self.stats.log.extend(commands)
        if capture_time is not None:
            self.stats.latencies_ms.append((time.monotonic() - capture_time) * 1000.0)

        # Step the physics in fixed control ticks so it keeps up with real time
        self._sim_debt += dt
        steps = 0
        while self._sim_debt >= self.swarm.ctrl_dt and steps < 50:
            self.swarm.step(self.commander.targets)
            self._sim_debt -= self.swarm.ctrl_dt
            steps += 1
        return commands

    def positions(self) -> np.ndarray:
        return self.swarm.positions()
