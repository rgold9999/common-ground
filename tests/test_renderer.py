"""Pixel-level checks for rendering behavior that matters for fairness:
the game must never reveal the ball's ground-truth position when the
camera doesn't currently detect it, or the "who has the ball?" guessing
game is pointless -- anyone could just look at the screen.
"""

import os

import pygame

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

pygame.init()
pygame.font.init()

from sim.config import PLAYER_COLORS
from sim.entities import BallSnapshot, BallState, PlayerSnapshot, WorldSnapshot
from sim.renderer import draw_belief_panel, draw_detection_rings, draw_room

BG_COLOR = (24, 24, 32)  # ROOM_BG_COLOR
FONT = pygame.font.Font(None, 16)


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


def _belief_bar_pixel(screen: pygame.Surface, x0: int, y0: int) -> tuple:
    # P1's bar is the first row drawn by draw_belief_panel, at
    # (x0+8, y0+48); sampling a few px in confirms a filled bar (P1's
    # distribution below is 0.9, so the bar is mostly full there).
    return screen.get_at((x0 + 8 + 5, y0 + 48 + 5))


def test_belief_panel_hides_the_bars_until_revealed():
    # same fairness principle as the ball-ring tests above, applied to
    # the belief model's own guess: the audience must not be able to
    # just read the live probability bars instead of actually guessing.
    dist = {"P1": 0.9, "P2": 0.05, "P3": 0.03, "UNKNOWN": 0.02}
    x0, y0 = 10, 10

    screen = _blank_screen()
    draw_belief_panel(screen, FONT, dist, "P1", 0.9, 0.3, x0=x0, y0=y0, reveal=True)
    assert _belief_bar_pixel(screen, x0, y0) == (*PLAYER_COLORS["P1"], 255)

    hidden_screen = _blank_screen()
    draw_belief_panel(hidden_screen, FONT, dist, "P1", 0.9, 0.3, x0=x0, y0=y0, reveal=False)
    assert _belief_bar_pixel(hidden_screen, x0, y0) != (*PLAYER_COLORS["P1"], 255)


def test_belief_panel_reveals_by_default():
    # the dev viewer has no audience guess to protect and never passes
    # reveal= explicitly -- its behavior must stay exactly as it was.
    dist = {"P1": 0.9, "P2": 0.05, "P3": 0.03, "UNKNOWN": 0.02}
    x0, y0 = 10, 10
    screen = _blank_screen()
    draw_belief_panel(screen, FONT, dist, "P1", 0.9, 0.3, x0=x0, y0=y0)
    assert _belief_bar_pixel(screen, x0, y0) == (*PLAYER_COLORS["P1"], 255)
