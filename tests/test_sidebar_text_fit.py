"""Regression guard for a real bug: several sidebar strings were sized
against pygame's default Arial fallback during development, then shipped
with the game's actual font (menlo,consolas,monospace -- noticeably
wider per character), and silently overflowed their panels or the game
window. Checks every fixed-width sidebar label/caption against the exact
font the game renders with, not a stand-in.
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

pygame.init()
pygame.font.init()

GAME_FONT = pygame.font.SysFont("menlo,consolas,monospace", 16)


def _fits(text: str, available_w: int) -> bool:
    return GAME_FONT.size(text)[0] <= available_w


def test_legend_rows_fit_their_panel():
    # sim/renderer.py draw_legend: panel_w=280, rows start at x0+32 or
    # x0+54 (the ring-color row, indented past two small ring icons)
    panel_w = 280
    assert _fits("pillar (blocks camera)", panel_w - 32 - 8)
    assert _fits("seen / not seen now", panel_w - 54 - 8)


def test_belief_panel_subtitle_and_title_fit():
    # sim/renderer.py draw_belief_panel: panel_w=280, text at x0+8
    panel_w = 280
    avail = panel_w - 8 - 8
    assert _fits("video analytics: cam+math", avail)
    assert _fits("guess: P1 (0.60)  H=1.10", avail)
    assert _fits("locked until you guess", avail)
    # UNKNOWN is a real, regularly-hit top_holder value and is abbreviated
    # to UNK in these lines specifically because the full word doesn't fit
    # (a real pre-existing overflow this test now guards against)
    assert _fits("guess: UNK (0.60)  H=1.10", avail)
    # the "before/after CONCORD" headers sit at the same x0+8 as the
    # subtitle -- "reconciled" is the longer of the two possible headers
    assert _fits("before CONCORD (cam+LLM)", avail)
    assert _fits("after CONCORD (reconciled)", avail)
    assert _fits("cert: UNK (0.60)  H=1.10", avail)
    # multi-agent layout (agent_summaries): one line per agent, indented
    # past a small color swatch (text starts at x0+20, not x0+8)
    assert _fits("cam1 → UNK (0.33)", panel_w - 20 - 8)


def test_custody_rows_fit_their_panel():
    # game/renderer.py draw_multi_custody_timelines: PANEL_W=300, header
    # at x0 (no padding); each row's "camN" label sits after a small
    # color swatch (text starts at x0+13), before the bar at x0+CUSTODY_LABEL_W
    panel_w = 300
    assert _fits("chain of custody (per camera)", panel_w)
    assert _fits("seen, assumed, unknown", panel_w)
    custody_label_w = 56
    for name in ("cam1", "cam2", "cam3"):
        assert _fits(name, custody_label_w - 13 - 3)


def test_claims_panel_subtitle_and_rows_fit():
    # game/renderer.py draw_claims_panel: PANEL_W=300; label line at
    # x0+8, guess line (with the longest possible suffix) at x0+20
    panel_w = 300
    assert _fits("guesses this round:", panel_w - 16)
    for label in (
        "audience",
        "embodied AI (3 cams + LLM)",
    ):
        assert _fits(label, panel_w - 16)
    for guess in ("UNKNOWN", "P1", "P2", "P3"):
        for suffix in (" (correct)", " (wrong)"):
            assert _fits(f"→ {guess}{suffix}", panel_w - 28)
