"""Pixel-level checks for rendering behavior that matters for fairness:
the game must never reveal the ball's ground-truth position when the
camera doesn't currently detect it, or the "who has the ball?" guessing
game is pointless -- anyone could just look at the screen.
"""

import os

import pygame

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from sim.entities import BallSnapshot, BallState, PlayerSnapshot, WorldSnapshot
from sim.renderer import draw_detection_rings, draw_room

BG_COLOR = (24, 24, 32)  # ROOM_BG_COLOR


def _snap(ball_pos=(500.0, 350.0)):
    return WorldSnapshot(
        t=0.0,
        players={"P1": PlayerSnapshot("P1", (500.0, 350.0))},
        ball=BallSnapshot(pos=ball_pos, state=BallState.HELD_VISIBLE, holder="P1"),
    )


def _blank_screen():
    pygame.init()
    screen = pygame.Surface((1000, 700))
    draw_room(screen)
    return screen


def _ring_was_drawn(screen: pygame.Surface, cx: int, cy: int) -> bool:
    # the ring is a width=2 stroke around radius BALL_RADIUS+5; scan a
    # small band of offsets rather than one exact pixel, since anti-
    # aliasing/rounding can shift exactly where the stroke lands by a pixel
    return any(screen.get_at((cx + r, cy)) != (*BG_COLOR, 255) for r in range(10, 15))


def test_undetected_ball_ring_hidden_when_requested():
    screen = _blank_screen()
    snap = _snap()
    bx, by = int(snap.ball.pos[0]), int(snap.ball.pos[1])

    draw_detection_rings(
        screen, snap, {"P1": True}, ball_detected=False, hide_undetected_ball=True
    )
    # nothing should have been drawn at the ball's ring position
    assert not _ring_was_drawn(screen, bx, by)


def test_undetected_ball_ring_shown_by_default():
    # dev-viewer behavior is unchanged: hide_undetected_ball defaults False
    screen = _blank_screen()
    snap = _snap()
    bx, by = int(snap.ball.pos[0]), int(snap.ball.pos[1])

    draw_detection_rings(screen, snap, {"P1": True}, ball_detected=False)
    assert _ring_was_drawn(screen, bx, by)


def test_detected_ball_ring_always_shown():
    screen = _blank_screen()
    snap = _snap()
    bx, by = int(snap.ball.pos[0]), int(snap.ball.pos[1])

    draw_detection_rings(
        screen, snap, {"P1": True}, ball_detected=True, hide_undetected_ball=True
    )
    assert _ring_was_drawn(screen, bx, by)
