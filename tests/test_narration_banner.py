"""The reveal banner grows to show the hybrid guesser's own explanation
text (game/guessers.py's hybrid_guess "detail", already computed every
round and previously discarded). It lives in the same top-center banner
used by every other build -- a separate strip at the very bottom of a
tall window turned out too easy to miss or clip on a shorter screen, so
it does not get its own on-screen position to re-litigate here.

Its text is free-form LLM/template output, unlike every other sidebar
string, so its length isn't known ahead of time -- these checks are
about wrapping/truncating whatever comes back, not a fixed string
fitting a fixed box.
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

pygame.init()
pygame.font.init()

from sim.config import ROOM_BG_COLOR, ROOM_H, ROOM_W
from sim.renderer import draw_room
from game.renderer import GAME_WINDOW_W, _first_clause, _wrap_to_lines, draw_reveal_banner

FONT = pygame.font.SysFont("menlo,consolas,monospace", 16)
BIG_FONT = pygame.font.SysFont("menlo,consolas,monospace", 28)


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


def test_first_clause_returns_the_first_sentence():
    # the per-camera reveal-banner lines get one short clause each, not
    # the full multi-sentence explanation the certified result gets below
    text = "P2 most likely has the ball, at 74% confidence. The camera has P2 in view right now."
    assert _first_clause(text, FONT, max_w=1000) == "P2 most likely has the ball, at 74% confidence"


def test_first_clause_ellipsizes_when_even_the_first_sentence_is_too_wide():
    text = "UNKNOWN right now, nobody is confidently holding the ball at all. More text after."
    clause = _first_clause(text, FONT, max_w=200)
    assert clause.endswith("...")
    assert FONT.size(clause)[0] <= 200


def test_reveal_banner_with_agent_narrations_smoke():
    # 3 per-camera lines above the certified explanation -- each camera is
    # now its own camera -> belief -> LLM stack narrating its own
    # (possibly wrong) view, not just a number, before CONCORD reconciles
    screen = pygame.Surface((GAME_WINDOW_W, 840))
    draw_room(screen)
    draw_reveal_banner(
        screen,
        FONT,
        BIG_FONT,
        "P1",
        "P1 most likely has the ball, at 95% confidence.",
        agent_narrations=[
            ("cam1", "P1 most likely has the ball, at 95% confidence.", (255, 255, 255)),
            ("cam2", "P1 most likely has the ball, at 95% confidence.", (170, 170, 255)),
            ("cam3", "Unknown right now. Nobody is confidently holding the ball.", (255, 200, 140)),
        ],
    )
    cx = ROOM_W // 2
    # the banner grew to fit 3 extra lines, but must still land well short
    # of mid-room -- same discipline as the explanation-only case above
    assert screen.get_at((cx, ROOM_H // 2)) == (*ROOM_BG_COLOR, 255)


def test_reveal_banner_without_explanation_is_unchanged_smoke():
    screen = pygame.Surface((GAME_WINDOW_W, 840))
    draw_reveal_banner(screen, FONT, BIG_FONT, "P1")


def test_reveal_banner_with_explanation_stays_near_the_top_of_the_room():
    # top-center, same real estate the question/thinking banners already
    # use -- never pushed down near the bottom of the window, which is
    # exactly what the user flagged as unreadable about the earlier,
    # separate bottom-strip version of this feature.
    screen = pygame.Surface((GAME_WINDOW_W, 840))
    draw_room(screen)
    draw_reveal_banner(
        screen,
        FONT,
        BIG_FONT,
        "P1",
        "Unknown right now. Nobody is confidently holding the ball, since the "
        "camera lost it behind the pillar before any handoff was seen and "
        "nobody has come back into view close enough to it since.",
    )
    cx = ROOM_W // 2
    # even with a 2-line explanation the banner's bottom edge (~y=212)
    # lands well short of mid-room; a point at mid-room must still be
    # plain background, not banner
    assert screen.get_at((cx, ROOM_H // 2)) == (*ROOM_BG_COLOR, 255)
