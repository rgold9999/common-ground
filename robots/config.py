"""Tunable constants for simulated robot agents (M7, stretch).

Robots are deliberately lower-fidelity sensors than the ceiling camera:
narrower FOV, shorter range, since they are down at floor level looking
across the room rather than down from above.
"""

from dataclasses import dataclass

ROBOT_IDS = ["R1", "R2"]
ROBOT_FOV_DEG = 140.0
ROBOT_RANGE = 420.0

ROBOT_COLORS = {
    "R1": (255, 140, 0),
    "R2": (170, 90, 220),
}


@dataclass(frozen=True)
class RobotPerceptionConfig:
    tick_interval_s: float = 0.25
