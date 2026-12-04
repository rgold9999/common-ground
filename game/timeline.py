"""Reconstruct a simple chain-of-custody timeline from the detection log:
a list of (holder, start_t, end_t) segments, with holder=None standing in
for "occluded/lost/unknown" stretches. Pure code, used both by the game UI
and the narrator's "what happened" framing.
"""

from __future__ import annotations

from dataclasses import dataclass

from belief.model import UNKNOWN


@dataclass(frozen=True)
class CustodySegment:
    holder: str | None
    start: float
    end: float
    # True: the camera actually saw it with this holder. False: no camera
    # evidence here -- holder (if any) is just the belief model's leaning
    # guess during the gap, not something anyone witnessed.
    confirmed: bool = True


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


def build_custody_segments_with_assumptions(
    event_log: list[dict],
    belief_history: list[tuple[float, str, float]],
    end_t: float,
    assume_threshold: float = 0.35,
) -> list[CustodySegment]:
    """Same bar as build_custody_segments, but every occlusion gap is
    subdivided using the belief model's own running guess at each moment
    in that gap (belief_history: (t, top_holder, top_prob) samples taken
    live during play). A sub-stretch where the belief model leans toward
    a specific player (top_prob >= assume_threshold) is marked
    confirmed=False with that holder -- "math's best guess, not seen" --
    instead of being lumped in with genuine toss-up uncertainty, which
    stays holder=None, confirmed=False.

    Non-gap segments (the camera actually saw a holder) are passed
    through unchanged, confirmed=True.
    """
    base = build_custody_segments(event_log, end_t)
    if not belief_history:
        return base

    out: list[CustodySegment] = []
    for seg in base:
        if seg.holder is not None:
            out.append(seg)
            continue
        samples = [(t, h, p) for t, h, p in belief_history if seg.start <= t < seg.end]
        if not samples:
            out.append(seg)
            continue

        def _label(h: str, p: float) -> str | None:
            return h if h != UNKNOWN and p >= assume_threshold else None

        cur_label = _label(*samples[0][1:])
        cur_start = seg.start
        for t, h, p in samples[1:]:
            label = _label(h, p)
            if label != cur_label:
                out.append(CustodySegment(cur_label, cur_start, t, confirmed=False))
                cur_label, cur_start = label, t
        out.append(CustodySegment(cur_label, cur_start, seg.end, confirmed=False))
    return out
