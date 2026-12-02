"""Tunable constants for the belief model. Tune these, not scattered magic
numbers in model.py.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class BeliefConfig:
    collapse_confidence: float = 0.95  # confidence on a directly-seen holder
    in_flight_confidence: float = 0.7  # softer confidence for a ball seen mid-flight, nearest player
    leak_rate_per_s: float = 0.4  # how fast confidence erodes once evidence stops
    unknown_leak_share: float = 0.3  # fraction of leaked mass that always goes to UNKNOWN
    handoff_reach_px: float = 150.0  # distance scale for "physically close enough to receive it"
    evidence_log_size: int = 8  # how many recent detection events to keep for the narrator
