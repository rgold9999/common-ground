"""Game-layer drawing: claims-vs-evidence panel, chain-of-custody timeline,
question prompt, reveal, and scoreboard. The physical scene itself (room,
players, ball, detection rings, belief bars) is drawn by sim/renderer.py;
this module only draws the round/game UI layered on top of it.

All persistent data panels live in a dedicated sidebar to the right of the
room (x >= ROOM_W), so they never sit on top of a player no matter what a
scenario's player positions are. The room itself (x in [0, ROOM_W)) stays
exactly the coordinate space sim/scenarios.py and perception/*.py were
tuned against -- only the window is wider, not the room.
"""

from __future__ import annotations

import pygame

from sim.config import PLAYER_COLORS, ROOM_W

from game.round import BACKPACK
from game.timeline import CustodySegment

PANEL_BG = (30, 30, 40)
CORRECT_COLOR = (80, 230, 120)
INCORRECT_COLOR = (230, 70, 70)
PENDING_COLOR = (190, 190, 190)
UNKNOWN_SEGMENT_COLOR = (90, 90, 100)
TEXT_COLOR = (225, 225, 225)

SIDEBAR_W = 320
SIDEBAR_X = ROOM_W + 10
GAME_WINDOW_W = ROOM_W + SIDEBAR_W
# The sidebar's stacked panels now add up to taller than the room itself
# (ROOM_H=700) -- the window has to be taller than the room to fit them,
# not equal to it. sim/renderer.py's draw_room() fills the whole surface
# and only outlines the room's own 1000x700 rect, so the extra strip
# below the room on the left just reads as plain background, same as
# the sidebar's own gaps between panels; nothing else needs to change.
GAME_WINDOW_H = 800
PANEL_W = SIDEBAR_W - 20

# Sidebar rows, top to bottom. Legend/belief/timeline show throughout a
# round; claims/scoreboard only appear once there's something to claim.
LEGEND_Y = 10
LEGEND_H = 154
BELIEF_Y = LEGEND_Y + LEGEND_H + 10
BELIEF_H = 166
TIMELINE_Y = BELIEF_Y + BELIEF_H + 28
TIMELINE_BAR_H = 22
CLAIMS_Y = TIMELINE_Y + TIMELINE_BAR_H + 20
CLAIMS_H = 150
SCOREBOARD_Y = CLAIMS_Y + CLAIMS_H + 10
SCOREBOARD_H = 150
FOOTER_Y = SCOREBOARD_Y + SCOREBOARD_H + 14

GUESSER_LABELS = {
    "audience": "audience",
    "belief_alone": "belief model alone",
    "llm_alone": "LLM alone (no belief state)",
    "hybrid": "hybrid (belief + LLM)",
}

# Shorter labels for the scoreboard panel, which also has to fit a
# correct/total (pct%) suffix on the same line.
SCOREBOARD_LABELS = {
    "audience": "audience",
    "belief_alone": "belief alone",
    "llm_alone": "LLM alone",
    "hybrid": "hybrid",
}


def _wrap_text(font: pygame.font.Font, text: str, max_w: int) -> list[str]:
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if font.size(candidate)[0] <= max_w:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def draw_claims_panel(
    screen: pygame.Surface,
    font: pygame.font.Font,
    guess_text: dict[str, str],
    correctness: dict[str, bool | None],
) -> None:
    panel_w, panel_h = PANEL_W, CLAIMS_H
    x0, y0 = SIDEBAR_X, CLAIMS_Y
    panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    pygame.draw.rect(panel, (*PANEL_BG, 220), (0, 0, panel_w, panel_h), border_radius=6)
    screen.blit(panel, (x0, y0))

    title = font.render("claims vs. evidence", True, TEXT_COLOR)
    screen.blit(title, (x0 + 8, y0 + 6))
    subtitle = font.render("who each guesser said has it:", True, (170, 170, 180))
    screen.blit(subtitle, (x0 + 8, y0 + 24))

    y = y0 + 46
    for guesser in ["audience", "belief_alone", "llm_alone", "hybrid"]:
        label = GUESSER_LABELS[guesser]
        guess = guess_text.get(guesser, "?")
        is_correct = correctness.get(guesser)
        color = (
            PENDING_COLOR
            if is_correct is None
            else (CORRECT_COLOR if is_correct else INCORRECT_COLOR)
        )
        mark = "" if is_correct is None else (" v" if is_correct else " x")
        for line_text in _wrap_text(font, f"{label}: {guess}{mark}", panel_w - 16):
            line = font.render(line_text, True, color)
            screen.blit(line, (x0 + 8, y))
            y += 18
        y += 4


def draw_custody_timeline(
    screen: pygame.Surface,
    font: pygame.font.Font,
    segments: list[CustodySegment],
    total_duration: float,
) -> None:
    bar_w, bar_h = PANEL_W, TIMELINE_BAR_H
    x0, y0 = SIDEBAR_X, TIMELINE_Y
    label = font.render("chain of custody", True, TEXT_COLOR)
    screen.blit(label, (x0, y0 - 18))

    pygame.draw.rect(screen, UNKNOWN_SEGMENT_COLOR, (x0, y0, bar_w, bar_h))
    if total_duration > 0:
        for seg in segments:
            color = (
                PLAYER_COLORS.get(seg.holder, UNKNOWN_SEGMENT_COLOR)
                if seg.holder
                else UNKNOWN_SEGMENT_COLOR
            )
            sx = x0 + int(bar_w * (seg.start / total_duration))
            ex = x0 + int(bar_w * (seg.end / total_duration))
            if ex > sx:
                pygame.draw.rect(screen, color, (sx, y0, ex - sx, bar_h))
    pygame.draw.rect(screen, (10, 10, 14), (x0, y0, bar_w, bar_h), width=1)


def draw_question_prompt(screen: pygame.Surface, font: pygame.font.Font) -> None:
    # Top-center, not mid-room: a mid-room panel this opaque would paint
    # directly over whatever player happens to be standing there.
    panel_w, panel_h = 460, 50
    x0 = ROOM_W // 2 - panel_w // 2
    y0 = 40
    panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    pygame.draw.rect(panel, (20, 20, 28, 235), (0, 0, panel_w, panel_h), border_radius=8)
    screen.blit(panel, (x0, y0))
    text = font.render("Who has the ball?  press 1/2/3  U=unknown  B=backpack", True, TEXT_COLOR)
    screen.blit(
        text, (x0 + panel_w // 2 - text.get_width() // 2, y0 + panel_h // 2 - text.get_height() // 2)
    )


def draw_thinking_banner(screen: pygame.Surface, font: pygame.font.Font) -> None:
    panel_w, panel_h = 460, 50
    x0 = ROOM_W // 2 - panel_w // 2
    y0 = 40
    panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    pygame.draw.rect(panel, (20, 20, 28, 235), (0, 0, panel_w, panel_h), border_radius=8)
    screen.blit(panel, (x0, y0))
    text = font.render("Asking the belief model and the LLM...", True, TEXT_COLOR)
    screen.blit(
        text, (x0 + panel_w // 2 - text.get_width() // 2, y0 + panel_h // 2 - text.get_height() // 2)
    )


def draw_reveal_banner(
    screen: pygame.Surface, font: pygame.font.Font, big_font: pygame.font.Font, ground_truth_holder: str
) -> None:
    """Deliberately large and high-contrast: this is the one moment that
    must be unmistakable, not just another small panel among others."""
    panel_w, panel_h = 560, 110
    x0 = ROOM_W // 2 - panel_w // 2
    y0 = 40
    panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    pygame.draw.rect(panel, (15, 60, 30, 245), (0, 0, panel_w, panel_h), border_radius=10)
    pygame.draw.rect(panel, (80, 230, 120), (0, 0, panel_w, panel_h), width=3, border_radius=10)
    screen.blit(panel, (x0, y0))

    title = big_font.render("ROUND OVER", True, (120, 255, 160))
    screen.blit(title, (x0 + panel_w // 2 - title.get_width() // 2, y0 + 10))
    if ground_truth_holder == BACKPACK:
        truth_text = "Ground truth: the ball was hidden in the backpack."
    else:
        truth_text = f"Ground truth: {ground_truth_holder} had the ball."
    text = font.render(truth_text, True, TEXT_COLOR)
    screen.blit(text, (x0 + panel_w // 2 - text.get_width() // 2, y0 + 50))
    hint = font.render("[space] next round   [1-4] jump to a scenario", True, (190, 190, 190))
    screen.blit(hint, (x0 + panel_w // 2 - hint.get_width() // 2, y0 + 74))


def draw_scoreboard(screen: pygame.Surface, font: pygame.font.Font, summary: list[dict]) -> None:
    panel_w, panel_h = PANEL_W, SCOREBOARD_H
    x0, y0 = SIDEBAR_X, SCOREBOARD_Y
    panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    pygame.draw.rect(panel, (*PANEL_BG, 220), (0, 0, panel_w, panel_h), border_radius=6)
    screen.blit(panel, (x0, y0))

    title = font.render("scoreboard", True, TEXT_COLOR)
    screen.blit(title, (x0 + 8, y0 + 6))

    y = y0 + 28
    for row in summary:
        label = SCOREBOARD_LABELS.get(row["guesser"], row["guesser"])
        line = font.render(
            f"{label}: {row['correct']}/{row['total']} ({row['accuracy']:.0%})", True, TEXT_COLOR
        )
        screen.blit(line, (x0 + 8, y))
        y += 22


def draw_footer_disclaimer(screen: pygame.Surface, font: pygame.font.Font) -> None:
    for i, line_text in enumerate(
        _wrap_text(font, "Demo only: ~10-20 rounds is not a statistically meaningful benchmark.", PANEL_W)
    ):
        line = font.render(line_text, True, (170, 170, 170))
        screen.blit(line, (SIDEBAR_X, FOOTER_Y + i * 18))
