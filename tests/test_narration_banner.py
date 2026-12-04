"""The narration banner surfaces the hybrid guesser's own explanation
text (game/guessers.py's hybrid_guess "detail", already computed every
round and previously discarded) at REVEAL. Its text is free-form
LLM/template output, unlike every other sidebar string, so its length
isn't known ahead of time -- these checks are about wrapping/truncating
whatever comes back, not a fixed string fitting a fixed box.
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

pygame.init()
pygame.font.init()

from game.renderer import (
    GAME_WINDOW_H,
    GAME_WINDOW_W,
    NARRATION_H,
    NARRATION_Y,
    _wrap_to_lines,
    draw_narration_banner,
)

FONT = pygame.font.SysFont("menlo,consolas,monospace", 16)


def test_wrap_to_lines_short_text_fits_on_one_line():
    lines = _wrap_to_lines(FONT, "P2 most likely has the ball.", max_w=500, max_lines=2)
    assert lines == ["P2 most likely has the ball."]


def test_wrap_to_lines_wraps_long_text_onto_two_lines():
    text = (
        "P2 most likely has the ball, at 74% confidence, based on the last "
        "direct sighting before it went behind the pillar."
    )
    lines = _wrap_to_lines(FONT, text, max_w=400, max_lines=2)
    assert len(lines) == 2
    for line in lines:
        assert FONT.size(line)[0] <= 400


def test_wrap_to_lines_truncates_with_ellipsis_when_it_does_not_fit():
    text = " ".join(["word"] * 60)
    lines = _wrap_to_lines(FONT, text, max_w=300, max_lines=2)
    assert len(lines) == 2
    assert lines[-1].endswith("...")
    assert FONT.size(lines[-1])[0] <= 300


def test_wrap_to_lines_handles_empty_text():
    assert _wrap_to_lines(FONT, "", max_w=300, max_lines=2) == []


def test_narration_banner_sits_fully_inside_the_window():
    assert NARRATION_Y + NARRATION_H <= GAME_WINDOW_H


def test_draw_narration_banner_smoke():
    screen = pygame.Surface((GAME_WINDOW_W, GAME_WINDOW_H))
    for text in (
        "",
        "P1 most likely has the ball, at 61% confidence.",
        "Unknown right now. Nobody is confidently holding the ball, since "
        "the camera lost it behind the pillar before any handoff was seen "
        "and nobody has come back into view close enough to it since.",
    ):
        draw_narration_banner(screen, FONT, text)
