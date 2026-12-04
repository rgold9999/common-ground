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
# + 20 for the caption line under the bar (solid/striped/gray legend),
# + 20 more before the next panel starts
CLAIMS_Y = TIMELINE_Y + TIMELINE_BAR_H + 40
CLAIMS_H = 150
SCOREBOARD_Y = CLAIMS_Y + CLAIMS_H + 10
SCOREBOARD_H = 150
FOOTER_Y = SCOREBOARD_Y + SCOREBOARD_H + 14

# Short on purpose: both panels render these on a single, un-wrapped
# line together with a guess value and a correct/total suffix, so a
# longer label ("belief model alone", "hybrid (belief + LLM)") was
# overflowing the sidebar's width. "Robot" names what belief_alone
# actually is: a camera feed plus Bayesian math, nothing else -- the
# same thing an on-device analytics box on a security camera would be.
GUESSER_LABELS = {
    "audience": "audience",
    "belief_alone": "robot only",
    "llm_alone": "LLM alone",
    "hybrid": "hybrid",
}
SCOREBOARD_LABELS = GUESSER_LABELS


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
        # One un-wrapped line per guesser, always -- a wrapped "label: value"
        # reads as two unrelated lines once it breaks mid-phrase, which is
        # what made an earlier version of this panel confusing to read.
        line = font.render(f"{label}: {guess}{mark}", True, color)
        screen.blit(line, (x0 + 8, y))
        y += 24


def _draw_custody_segment(
    screen: pygame.Surface, sx: int, ex: int, y0: int, bar_h: int, color: tuple, confirmed: bool
) -> None:
    """Solid fill when the camera actually saw this holder. When it's
    just the belief model's leaning guess during an occlusion gap
    (confirmed=False, a real player color), draw it as a pinstripe
    instead -- alternating bars of that color and the "unknown" gray --
    so an assumption reads visibly differently from a witnessed fact,
    without needing a separate legend lookup."""
    if ex <= sx:
        return
    if confirmed or color == UNKNOWN_SEGMENT_COLOR:
        pygame.draw.rect(screen, color, (sx, y0, ex - sx, bar_h))
        return
    stripe_w = 4
    x = sx
    i = 0
    while x < ex:
        w = min(stripe_w, ex - x)
        c = color if i % 2 == 0 else UNKNOWN_SEGMENT_COLOR
        pygame.draw.rect(screen, c, (x, y0, w, bar_h))
        x += stripe_w
        i += 1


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
            _draw_custody_segment(screen, sx, ex, y0, bar_h, color, seg.confirmed)
    pygame.draw.rect(screen, (10, 10, 14), (x0, y0, bar_w, bar_h), width=1)

    caption = font.render("seen / assumed (striped) / unknown", True, (170, 170, 180))
    screen.blit(caption, (x0, y0 + bar_h + 4))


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

    col_guesser_x = x0 + 8
    col_score_x = x0 + 150
    col_acc_x = x0 + 230
    header_y = y0 + 30
    for text_, cx in (("GUESSER", col_guesser_x), ("SCORE", col_score_x), ("ACC", col_acc_x)):
        screen.blit(font.render(text_, True, (150, 150, 160)), (cx, header_y))
    rule_y = header_y + 20
    pygame.draw.line(screen, (90, 90, 100), (x0 + 8, rule_y), (x0 + panel_w - 8, rule_y), width=1)

    y = rule_y + 8
    for row in summary:
        label = SCOREBOARD_LABELS.get(row["guesser"], row["guesser"])
        screen.blit(font.render(label, True, TEXT_COLOR), (col_guesser_x, y))
        screen.blit(font.render(f"{row['correct']}/{row['total']}", True, TEXT_COLOR), (col_score_x, y))
        screen.blit(font.render(f"{row['accuracy']:.0%}", True, TEXT_COLOR), (col_acc_x, y))
        y += 24


def draw_footer_disclaimer(screen: pygame.Surface, font: pygame.font.Font) -> None:
    for i, line_text in enumerate(
        _wrap_text(font, "Demo only: ~10-20 rounds is not a statistically meaningful benchmark.", PANEL_W)
    ):
        line = font.render(line_text, True, (170, 170, 170))
        screen.blit(line, (SIDEBAR_X, FOOTER_Y + i * 18))
