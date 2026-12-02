"""Mutable playback wrapper around a (pure, stateless) Scenario.

World just tracks "where are we in time" and whether we're paused; all
actual state (positions, ball holder) is computed fresh from the scenario
each time, which is what makes playback deterministic and restarts trivial.
"""

from __future__ import annotations

from sim.entities import WorldSnapshot
from sim.scenarios import Scenario


class World:
    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.t = 0.0
        self.paused = False
        self.finished = False

    def restart(self) -> None:
        self.t = 0.0
        self.paused = False
        self.finished = False

    def step(self, dt: float) -> None:
        if self.paused or self.finished:
            return
        self.t += dt
        if self.t >= self.scenario.duration_s:
            self.t = self.scenario.duration_s
            self.finished = True

    def toggle_pause(self) -> None:
        self.paused = not self.paused

    def snapshot(self) -> WorldSnapshot:
        return self.scenario.snapshot_at(self.t)
