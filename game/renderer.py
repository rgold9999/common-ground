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
GAME_WINDOW_H = 840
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
CLAIMS_H = 226  # 4 guessers x 2 lines each (label, then its guess) + header
SCOREBOARD_Y = CLAIMS_Y + CLAIMS_H + 10
SCOREBOARD_H = 150

# Named to match the sidebar's "video analytics" panel exactly --
# belief_alone IS that panel's output, taken directly, no LLM; calling
# it "robot only" or "belief only" elsewhere was a second, competing
# name for the same thing and read as a different concept. "video
# analytics" names what it actually is: the same math-over-detections
# category of thing already deployed in commercial camera analytics
# today -- naming the familiar real-world category, same reasoning as
# "LLM only (chatbot, no math)" below. "embodied AI" for hybrid is
# deliberate, not just a label swap: hybrid is the one guesser that
# actually runs all three layers (camera -> belief -> LLM), i.e. the
# full stack this project is pitching as "embodied AI" -- the other
# three are baselines/ablations (human, math with no LLM, LLM with no
# belief state) that exist to show why each layer matters, not
# equally-valid alternatives to it.
GUESSER_LABELS = {
    "audience": "audience",
    "belief_alone": "analytics",
    "llm_alone": "LLM only",
    "hybrid": "embodied AI",
}
SCOREBOARD_LABELS = GUESSER_LABELS

# Live audiences kept losing track of what actually differs between the
# three non-audience guessers, even after the naming cleanup above --
# the names alone don't say what each one does or doesn't see. These
# spell it out, parallel across rows so the pattern (camera is common to
# all three; math and LLM are the two things being toggled) reads at a
# glance: belief only has the math but not the LLM, LLM only has the LLM
# but not the math, embodied AI has both. Claims-panel only -- the
# scoreboard's columns are too narrow for this, so SCOREBOARD_LABELS
# above (short names) is unchanged.
#
# llm_alone's descriptor got a second round of live feedback: "doesn't
# embodied AI always have an LLM, so what's the point of LLM alone?"
# People weren't missing the inputs (cam/math/LLM reads fine) -- they
# didn't know WHY this row exists at all. It's not a weaker version of
# embodied AI for its own sake: it's today's common "chatbot read the
# camera log" pattern (no tracking math underneath), shown specifically
# to demonstrate that embodied AI beats it. "chatbot" names that role
# directly instead of only listing its inputs. belief_alone got the
# same treatment -- "video analytics" names ITS real-world category
# (the same math-over-detections thing commercial camera systems
# already do, no LLM), not just a shorter technical label.
CLAIMS_LABELS = {
    "audience": "audience",
    "belief_alone": "video analytics (cam+math)",
    "llm_alone": "LLM only (chatbot, no math)",
    "hybrid": "embodied AI (cam+math+LLM)",
}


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

    title = font.render("claims vs. actual", True, TEXT_COLOR)
    screen.blit(title, (x0 + 8, y0 + 6))
    subtitle = font.render("guesses this round:", True, (170, 170, 180))
    screen.blit(subtitle, (x0 + 8, y0 + 24))

    y = y0 + 48
    for guesser in ["audience", "belief_alone", "llm_alone", "hybrid"]:
        label = CLAIMS_LABELS[guesser]
        guess = guess_text.get(guesser, "?")
        is_correct = correctness.get(guesser)
        color = (
            PENDING_COLOR
            if is_correct is None
            else (CORRECT_COLOR if is_correct else INCORRECT_COLOR)
        )
        # Spelled out, not a bare checkmark/x -- easier to read correctly
        # from across a room, and no symbol to misread.
        suffix = "" if is_correct is None else (" (correct)" if is_correct else " (wrong)")
        # Two fixed lines per guesser (label, then its guess) instead of
        # one long "label: guess (correct)" line or a word-wrapped one --
        # guaranteed to never overflow or wrap unpredictably, regardless
        # of how long a label or guess value is.
        screen.blit(font.render(label, True, TEXT_COLOR), (x0 + 8, y))
        screen.blit(font.render(f"→ {guess}{suffix}", True, color), (x0 + 20, y + 18))
        y += 42


def _draw_custody_segment(
    screen: pygame.Surface, sx: int, ex: int, y0: int, bar_h: int, color: tuple, confirmed: bool
) -> None:
    """Solid fill when the camera actually saw this holder. When it's
    just the belief model's leaning guess during an occlusion gap
    (confirmed=False, a real player color), draw a diagonal hazard-stripe
    pattern in that color over the "unknown" gray instead of a solid
    fill -- a clearly distinct *pattern*, not just a dimmer color, so an
    assumption reads as visibly different from a witnessed fact even at
    a glance across the room."""
    if ex <= sx:
        return
    if confirmed or color == UNKNOWN_SEGMENT_COLOR:
        pygame.draw.rect(screen, color, (sx, y0, ex - sx, bar_h))
        return
    pygame.draw.rect(screen, UNKNOWN_SEGMENT_COLOR, (sx, y0, ex - sx, bar_h))
    prev_clip = screen.get_clip()
    screen.set_clip(pygame.Rect(sx, y0, ex - sx, bar_h))
    spacing = 7
    for x in range(sx - bar_h, ex + bar_h, spacing):
        pygame.draw.line(screen, color, (x, y0 + bar_h), (x + bar_h, y0), width=3)
    screen.set_clip(prev_clip)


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

    caption = font.render("seen, assumed, unknown", True, (170, 170, 180))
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
    text = font.render("Asking video analytics and the LLM...", True, TEXT_COLOR)
    screen.blit(
        text, (x0 + panel_w // 2 - text.get_width() // 2, y0 + panel_h // 2 - text.get_height() // 2)
    )


def draw_reveal_banner(
    screen: pygame.Surface,
    font: pygame.font.Font,
    big_font: pygame.font.Font,
    ground_truth_holder: str,
    hybrid_explanation: str | None = None,
) -> None:
    """Deliberately large and high-contrast: this is the one moment that
    must be unmistakable, not just another small panel among others.

    Also where the embodied AI's own explanation of its answer shows up
    (hybrid_guess()'s "detail" text, computed every round and otherwise
    discarded) -- it grows this same top-center banner downward rather
    than living in its own strip at the bottom of the window, which read
    as too easy to miss or clip on a shorter screen."""
    panel_w = 620
    x0 = ROOM_W // 2 - panel_w // 2
    y0 = 40
    explanation_lines = (
        _wrap_to_lines(font, hybrid_explanation, panel_w - 40, max_lines=3)
        if hybrid_explanation
        else []
    )
    panel_h = 110 if not explanation_lines else 124 + len(explanation_lines) * 20 + 8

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

    if explanation_lines:
        pygame.draw.line(screen, (60, 110, 75), (x0 + 16, y0 + 98), (x0 + panel_w - 16, y0 + 98), width=1)
        label = font.render("embodied AI says:", True, (170, 230, 190))
        screen.blit(label, (x0 + 16, y0 + 104))
        for i, line in enumerate(explanation_lines):
            screen.blit(font.render(line, True, TEXT_COLOR), (x0 + 16, y0 + 124 + i * 20))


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


def _wrap_to_lines(font: pygame.font.Font, text: str, max_w: int, max_lines: int) -> list[str]:
    """Greedy word-wrap against the real font, capped at max_lines (the
    last one ellipsized if the text doesn't fit) -- this banner's text is
    free-form LLM/template output, so unlike every other sidebar string
    its length isn't known ahead of time."""
    words = text.split()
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
        if len(lines) == max_lines:
            break
    if current and len(lines) < max_lines:
        lines.append(current)

    if len(lines) == max_lines:
        last = lines[-1]
        while font.size(f"{last}...")[0] > max_w and " " in last:
            last = last.rsplit(" ", 1)[0]
        remaining_words = text.split()[sum(len(l.split()) for l in lines[:-1]) :]
        if " ".join(remaining_words) != last:
            last = f"{last}..."
        lines[-1] = last
    return lines
