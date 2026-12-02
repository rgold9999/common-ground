"""Reconstruct a simple chain-of-custody timeline from the detection log:
a list of (holder, start_t, end_t) segments, with holder=None standing in
for "occluded/lost/unknown" stretches. Pure code, used both by the game UI
and the narrator's "what happened" framing.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CustodySegment:
    holder: str | None
    start: float
    end: float


def build_custody_segments(event_log: list[dict], end_t: float) -> list[CustodySegment]:
    segments: list[CustodySegment] = []
    current_holder: str | None = None
    current_start = 0.0

    for e in event_log:
        if e["type"] == "ball_seen" and e.get("holder"):
            holder = e["holder"]
            if holder != current_holder:
                if current_start < e["t"]:
                    segments.append(CustodySegment(current_holder, current_start, e["t"]))
                current_holder = holder
                current_start = e["t"]
        elif e["type"] == "ball_lost":
            if current_holder is not None and current_start < e["t"]:
                segments.append(CustodySegment(current_holder, current_start, e["t"]))
            current_holder = None
            current_start = e["t"]

    if current_start < end_t:
        segments.append(CustodySegment(current_holder, current_start, end_t))
    return segments
