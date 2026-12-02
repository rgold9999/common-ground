"""Pure geometry: field-of-view and line-of-sight checks.

No randomness and no I/O here, so this is the easiest layer to unit test.
Occlusion and noise are applied on top of this in perception/camera.py and
perception/noise.py.
"""

from __future__ import annotations

import math

import pygame

from sim.entities import Camera, Occluder

Point = tuple[float, float]


def _angle_deg(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dy, dx)) % 360.0


def _angle_diff(a: float, b: float) -> float:
    d = (a - b) % 360.0
    if d > 180.0:
        d -= 360.0
    return abs(d)


def in_fov(camera: Camera, point: Point) -> bool:
    dx = point[0] - camera.pos[0]
    dy = point[1] - camera.pos[1]
    dist = math.hypot(dx, dy)
    if dist > camera.range:
        return False
    if dist == 0:
        return True
    angle = _angle_deg(dx, dy)
    return _angle_diff(angle, camera.facing_deg % 360.0) <= camera.fov_deg / 2.0


def _closest_point_on_segment(p0: Point, p1: Point, point: Point) -> tuple[Point, float]:
    x0, y0 = p0
    x1, y1 = p1
    px, py = point
    dx, dy = x1 - x0, y1 - y0
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return p0, 0.0
    t = ((px - x0) * dx + (py - y0) * dy) / length_sq
    t_clamped = max(0.0, min(1.0, t))
    return (x0 + t_clamped * dx, y0 + t_clamped * dy), t_clamped


def circle_blocks_segment(p0: Point, p1: Point, center: Point, radius: float) -> bool:
    """True if a circular body sits between p0 and p1 (not AT either end).

    The exclusion near t=0/t=1 means a body can't occlude its own position
    (p1 is usually the target itself, and p0 is the camera).
    """
    closest, t = _closest_point_on_segment(p0, p1, center)
    if t <= 0.02 or t >= 0.98:
        return False
    dx = closest[0] - center[0]
    dy = closest[1] - center[1]
    return math.hypot(dx, dy) < radius


def rect_blocks_segment(p0: Point, p1: Point, rect: tuple[float, float, float, float]) -> bool:
    rx, ry, rw, rh = rect
    return pygame.Rect(rx, ry, rw, rh).clipline(p0, p1) != ()


def line_of_sight_clear(
    p0: Point,
    p1: Point,
    occluders: list[Occluder],
    blocker_circles: list[tuple[Point, float]],
) -> bool:
    for occ in occluders:
        if rect_blocks_segment(p0, p1, occ.rect):
            return False
    for center, radius in blocker_circles:
        if circle_blocks_segment(p0, p1, center, radius):
            return False
    return True
