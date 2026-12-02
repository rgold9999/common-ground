"""Wraps one of sim/scenarios.py's existing scenarios with scripted robot
paths on top, without touching the base scenario at all. The robots don't
affect the ball/players; they're independent observers riding along.
"""

from __future__ import annotations

from dataclasses import dataclass

from sim.scenarios import Scenario, get_scenario

from robots.path import Path, facing_deg_at, pos_at


@dataclass(frozen=True)
class RobotScenario:
    base: Scenario
    robot_paths: dict[str, Path]

    def robot_pos(self, robot_id: str, t: float) -> tuple[float, float]:
        return pos_at(self.robot_paths[robot_id], t)

    def robot_facing(self, robot_id: str, t: float) -> float:
        return facing_deg_at(self.robot_paths[robot_id], t, self.base.duration_s)


def build_demo_robot_scenario() -> RobotScenario:
    # simple_passes (key "1") gives the robots a wide, mostly-unoccluded
    # room to patrol across; everything about the ball/players is exactly
    # M1-M6's existing scenario, unmodified.
    base = get_scenario("1")
    # Scenario 1's triangle is P1(150,200), P2(480,150), P3(280,580);
    # patrol loops are centered close to that cluster (not the room's
    # geometric center) so the robots are usually, but not always, within
    # range and facing the ball -- occasional, meaningful disagreement
    # instead of either "always" or "never".
    r1: Path = [
        (0.0, (300.0, 200.0)),
        (6.0, (420.0, 320.0)),
        (12.0, (300.0, 440.0)),
        (18.0, (180.0, 320.0)),
        (24.0, (300.0, 200.0)),
    ]
    r2: Path = [
        (0.0, (450.0, 450.0)),
        (6.0, (200.0, 450.0)),
        (12.0, (150.0, 250.0)),
        (18.0, (400.0, 200.0)),
        (24.0, (450.0, 450.0)),
    ]
    return RobotScenario(base=base, robot_paths={"R1": r1, "R2": r2})
