"""Scripted-path interpolation for robots, deliberately kept separate from
sim/scenarios.py's identical-looking helper: robots are an independently
pluggable layer meant to be swappable for a real driver (e.g. Isaac Sim)
without touching the core sim, so they get their own small, self-contained
path utility rather than importing a "private" helper across that boundary.
"""

from __future__ import annotations

import math

Keyframe = tuple[float, tuple[float, float]]
Path = list[Keyframe]


def _lerp(a: tuple[float, float], b: tuple[float, float], frac: float) -> tuple[float, float]:
    frac = max(0.0, min(1.0, frac))
    return (a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac)


def pos_at(path: Path, t: float) -> tuple[float, float]:
    if t <= path[0][0]:
        return path[0][1]
    if t >= path[-1][0]:
        return path[-1][1]
    for (t0, p0), (t1, p1) in zip(path, path[1:]):
        if t0 <= t <= t1:
            frac = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return _lerp(p0, p1, frac)
    return path[-1][1]


def facing_deg_at(path: Path, t: float, duration_s: float, eps: float = 0.1) -> float:
    """Heading derived from the direction of travel; defaults to facing
    south (90 deg, matching the ceiling camera's convention) when stationary."""
    p0 = pos_at(path, max(0.0, t - eps))
    p1 = pos_at(path, min(duration_s, t + eps))
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    if dx == 0.0 and dy == 0.0:
        return 90.0
    return math.degrees(math.atan2(dy, dx)) % 360.0
