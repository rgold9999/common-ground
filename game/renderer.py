"""Game-layer drawing: claims-vs-evidence panel, chain-of-custody timeline,
question prompt, reveal, and scoreboard. The physical scene itself (room,
players, ball, detection rings, belief bars) is drawn by sim/renderer.py;
this module only draws the round/game UI layered on top of it.
"""

from __future__ import annotations

import pygame

from sim.config import PLAYER_COLORS, ROOM_H, ROOM_W

from game.timeline import CustodySegment

PANEL_BG = (30, 30, 40)
CORRECT_COLOR = (80, 230, 120)
INCORRECT_COLOR = (230, 70, 70)
PENDING_COLOR = (190, 190, 190)
UNKNOWN_SEGMENT_COLOR = (90, 90, 100)
TEXT_COLOR = (225, 225, 225)

# Shared bottom-of-screen layout (top-to-bottom): claims/scoreboard panels,
# then the custody timeline bar, then the one-line footer disclaimer.
BOTTOM_PANEL_HEIGHT = 150
TIMELINE_BAR_H = 22
TIMELINE_Y = ROOM_H - 70
BOTTOM_PANEL_Y = TIMELINE_Y - 18 - BOTTOM_PANEL_HEIGHT
FOOTER_Y = ROOM_H - 20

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


def draw_claims_panel(
    screen: pygame.Surface,
    font: pygame.font.Font,
    guess_text: dict[str, str],
    correctness: dict[str, bool | None],
) -> None:
    panel_w, panel_h = 300, BOTTOM_PANEL_HEIGHT
    x0, y0 = 10, BOTTOM_PANEL_Y
    panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    pygame.draw.rect(panel, (*PANEL_BG, 220), (0, 0, panel_w, panel_h), border_radius=6)
    screen.blit(panel, (x0, y0))

    title = font.render("claims vs. evidence", True, TEXT_COLOR)
    screen.blit(title, (x0 + 8, y0 + 6))

    y = y0 + 30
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
        line = font.render(f"{label}: {guess}{mark}", True, color)
        screen.blit(line, (x0 + 8, y))
        y += 22


def draw_custody_timeline(
    screen: pygame.Surface,
    font: pygame.font.Font,
    segments: list[CustodySegment],
    total_duration: float,
) -> None:
    bar_w, bar_h = ROOM_W - 20, TIMELINE_BAR_H
    x0, y0 = 10, TIMELINE_Y
    label = font.render("chain of custody", True, TEXT_COLOR)
    screen.blit(label, (x0, y0 - 18))

    pygame.draw.rect(screen, UNKNOWN_SEGMENT_COLOR, (x0, y0, bar_w, bar_h))
    if total_duration <= 0:
        return
    for seg in segments:
        color = PLAYER_COLORS.get(seg.holder, UNKNOWN_SEGMENT_COLOR) if seg.holder else UNKNOWN_SEGMENT_COLOR
        sx = x0 + int(bar_w * (seg.start / total_duration))
        ex = x0 + int(bar_w * (seg.end / total_duration))
        if ex > sx:
            pygame.draw.rect(screen, color, (sx, y0, ex - sx, bar_h))
    pygame.draw.rect(screen, (10, 10, 14), (x0, y0, bar_w, bar_h), width=1)


def draw_question_prompt(screen: pygame.Surface, font: pygame.font.Font) -> None:
    panel_w, panel_h = 420, 50
    x0 = ROOM_W // 2 - panel_w // 2
    y0 = ROOM_H // 2 - panel_h // 2
    panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    pygame.draw.rect(panel, (20, 20, 28, 235), (0, 0, panel_w, panel_h), border_radius=8)
    screen.blit(panel, (x0, y0))
    text = font.render("Who has the ball?  press 1 / 2 / 3 / U(nknown)", True, TEXT_COLOR)
    screen.blit(text, (x0 + panel_w // 2 - text.get_width() // 2, y0 + panel_h // 2 - text.get_height() // 2))


def draw_thinking_banner(screen: pygame.Surface, font: pygame.font.Font) -> None:
    panel_w, panel_h = 420, 50
    x0 = ROOM_W // 2 - panel_w // 2
    y0 = ROOM_H // 2 - panel_h // 2
    panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    pygame.draw.rect(panel, (20, 20, 28, 235), (0, 0, panel_w, panel_h), border_radius=8)
    screen.blit(panel, (x0, y0))
    text = font.render("Asking the belief model and the LLM...", True, TEXT_COLOR)
    screen.blit(text, (x0 + panel_w // 2 - text.get_width() // 2, y0 + panel_h // 2 - text.get_height() // 2))


def draw_reveal_banner(
    screen: pygame.Surface, font: pygame.font.Font, ground_truth_holder: str
) -> None:
    panel_w, panel_h = 420, 50
    x0 = ROOM_W // 2 - panel_w // 2
    y0 = 50
    panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    pygame.draw.rect(panel, (20, 20, 28, 235), (0, 0, panel_w, panel_h), border_radius=8)
    screen.blit(panel, (x0, y0))
    text = font.render(
        f"Ground truth: {ground_truth_holder} had the ball.  [space] next round", True, TEXT_COLOR
    )
    screen.blit(text, (x0 + panel_w // 2 - text.get_width() // 2, y0 + panel_h // 2 - text.get_height() // 2))


def draw_scoreboard(screen: pygame.Surface, font: pygame.font.Font, summary: list[dict]) -> None:
    panel_w, panel_h = 300, BOTTOM_PANEL_HEIGHT
    x0, y0 = ROOM_W - panel_w - 10, BOTTOM_PANEL_Y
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
    text = font.render(
        "Demo only: ~10-20 rounds is not a statistically meaningful benchmark.",
        True,
        (170, 170, 170),
    )
    screen.blit(text, (ROOM_W // 2 - text.get_width() // 2, FOOTER_Y))
