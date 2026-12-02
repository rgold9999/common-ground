"""Plain data types describing the world at a single instant.

These are ground truth types: the sim knows them exactly. Perception
(sim/../perception) only ever sees a degraded, partial view derived from
this state, never this state itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class BallState(Enum):
    HELD_VISIBLE = "held_visible"
    HELD_CONCEALED = "held_concealed"
    IN_FLIGHT = "in_flight"
    HIDDEN_CONTAINER = "hidden_container"


@dataclass(frozen=True)
class PlayerSnapshot:
    id: str
    pos: tuple[float, float]


@dataclass(frozen=True)
class BallSnapshot:
    pos: tuple[float, float]
    state: BallState
    holder: str | None  # None while in flight or hidden in a container
    container: str | None = None  # set when state is HIDDEN_CONTAINER
    # set during IN_FLIGHT: the (thrower, receiver) of the current pass, so
    # perception can treat their own bodies as unable to occlude their own
    # throw while still letting an uninvolved bystander block it
    in_flight_pair: tuple[str, str] | None = None


@dataclass(frozen=True)
class WorldSnapshot:
    t: float
    players: dict[str, PlayerSnapshot]
    ball: BallSnapshot


@dataclass(frozen=True)
class Occluder:
    name: str
    rect: tuple[float, float, float, float]  # x, y, w, h


@dataclass(frozen=True)
class Camera:
    pos: tuple[float, float]
    facing_deg: float
    fov_deg: float
    range: float
