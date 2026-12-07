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

from game.timeline import CustodySegment

PANEL_BG = (30, 30, 40)
CORRECT_COLOR = (80, 230, 120)
INCORRECT_COLOR = (230, 70, 70)
PENDING_COLOR = (190, 190, 190)
UNKNOWN_SEGMENT_COLOR = (90, 90, 100)
TEXT_COLOR = (225, 225, 225)
# A neutral sample color for the custody legend's "seen"/"assumed" chips --
# real bars use each actual holder's PLAYER_COLORS, which this deliberately
# doesn't match, so a legend chip never looks like it's claiming "P2 (or
# whoever this color is) specifically means seen/assumed".
CUSTODY_LEGEND_SAMPLE_COLOR = (120, 170, 220)

SIDEBAR_W = 320
SIDEBAR_X = ROOM_W + 10
GAME_WINDOW_W = ROOM_W + SIDEBAR_W
# The sidebar's stacked panels now add up to taller than the room itself
# (ROOM_H=700) -- the window has to be taller than the room to fit them,
# not equal to it. sim/renderer.py's draw_room() fills the whole surface
# and only outlines the room's own 1000x700 rect, so the extra strip
# below the room on the left just reads as plain background, same as
# the sidebar's own gaps between panels; nothing else needs to change.
GAME_WINDOW_H = 856  # recomputed for the taller belief panel (+18) and shorter claims panel (-42)
PANEL_W = SIDEBAR_W - 20

# Sidebar rows, top to bottom. Legend/belief/timeline show throughout a
# round; claims/scoreboard only appear once there's something to claim.
LEGEND_Y = 10
LEGEND_H = 136  # one fewer row (backpack) than before the hidden_container scenario was dropped
BELIEF_Y = LEGEND_Y + LEGEND_H + 10
BELIEF_H = 236  # 3 per-agent lines + divider + "before/after CONCORD" headers + cert line + bars
TIMELINE_Y = BELIEF_Y + BELIEF_H + 28
# One thin bar per camera agent (not one merged bar) -- draw_multi_custody_timelines
# draws exactly 3 rows (this project's fixed agent count, like BELIEF_H above).
CUSTODY_ROW_H = 16
CUSTODY_ROW_GAP = 6
CUSTODY_LABEL_W = 56  # fits "cam1"/"cam2"/"cam3" (40px) after the swatch+gap (13px), + 3px before the bar
# 3 rows + the shared caption line under them (4px gap + ~19px of text,
# rounded up with a little slack) -- verified against a render, not guessed.
TIMELINE_GROUP_H = 3 * (CUSTODY_ROW_H + CUSTODY_ROW_GAP) + 24
CLAIMS_Y = TIMELINE_Y + TIMELINE_GROUP_H + 20
CLAIMS_H = 142  # 2 guessers x 2 lines each (label, then its guess) + header: 48 + 2*42 + 10
SCOREBOARD_Y = CLAIMS_Y + CLAIMS_H + 10
SCOREBOARD_H = 150

# Scoring is audience vs. embodied AI only now -- a third row,
# belief_alone/"video analytics" (the belief model's own top holder,
# bypassing the LLM entirely), was dropped after live feedback: with
# only two real contestants (a person vs. the robot), a third
# almost-identical-looking row read as clutter and the name "video
# analytics" invited confusion with the sidebar's belief panel, which
# still shows that same math (see sim/renderer.py's
# draw_belief_panel(agent_summaries=...)) as the robot's own working,
# not a separate guess. An LLM-given-only-the-raw-log guesser was
# dropped earlier for a similar reason -- see STATUS.md for both.
#
# "embodied AI" for hybrid is deliberate, not just a label: hybrid is
# the one guesser that runs the full stack -- 3 camera agents ->
# belief/concord.py's CONCORD fusion -> the LLM narrator -- i.e. what
# this project is actually pitching as "embodied AI," not a single
# camera's math.
GUESSER_LABELS = {
    "audience": "audience",
    "hybrid": "embodied AI",
}
SCOREBOARD_LABELS = GUESSER_LABELS

CLAIMS_LABELS = {
    "audience": "audience",
    "hybrid": "embodied AI (3 cams + LLM)",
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
    for guesser in ["audience", "hybrid"]:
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


def draw_multi_custody_timelines(
    screen: pygame.Surface,
    font: pygame.font.Font,
    per_cam_segments: list[list[CustodySegment]],
    cam_labels: list[str],
    cam_colors: list[tuple[int, int, int]],
    total_duration: float,
) -> None:
    """One thin bar per camera agent, not one merged bar -- each built
    from that camera's own raw event log (session.event_logs[i]), so
    disagreement between agents is visible directly as different colors
    at the same x position across rows, not something you have to take
    on faith from a single combined bar. A color swatch + short label
    (cam1/cam2/cam3) on the left of each row matches that camera's FOV
    cone color on screen (sim.config.AGENT_CAMERA_COLORS), so a viewer
    can tie a row here back to a specific camera in the room."""
    x0, y0 = SIDEBAR_X, TIMELINE_Y
    label = font.render("chain of custody (per camera)", True, TEXT_COLOR)
    screen.blit(label, (x0, y0 - 18))

    bar_x0 = x0 + CUSTODY_LABEL_W
    bar_w = PANEL_W - CUSTODY_LABEL_W
    row_y = y0
    for cam_label, color, segments in zip(cam_labels, cam_colors, per_cam_segments):
        pygame.draw.circle(screen, color, (x0 + 5, row_y + CUSTODY_ROW_H // 2), 4)
        name_text = font.render(cam_label, True, TEXT_COLOR)
        screen.blit(name_text, (x0 + 13, row_y + CUSTODY_ROW_H // 2 - name_text.get_height() // 2))

        pygame.draw.rect(screen, UNKNOWN_SEGMENT_COLOR, (bar_x0, row_y, bar_w, CUSTODY_ROW_H))
        if total_duration > 0:
            for seg in segments:
                seg_color = (
                    PLAYER_COLORS.get(seg.holder, UNKNOWN_SEGMENT_COLOR)
                    if seg.holder
                    else UNKNOWN_SEGMENT_COLOR
                )
                sx = bar_x0 + int(bar_w * (seg.start / total_duration))
                ex = bar_x0 + int(bar_w * (seg.end / total_duration))
                _draw_custody_segment(screen, sx, ex, row_y, CUSTODY_ROW_H, seg_color, seg.confirmed)
        pygame.draw.rect(screen, (10, 10, 14), (bar_x0, row_y, bar_w, CUSTODY_ROW_H), width=1)
        row_y += CUSTODY_ROW_H + CUSTODY_ROW_GAP

    _draw_custody_legend(screen, font, x0, row_y + 4)


def _draw_custody_legend(screen: pygame.Surface, font: pygame.font.Font, x0: int, y0: int) -> None:
    """A real swatch of each of the three things a custody bar can show --
    solid color (seen), diagonal stripe (assumed), solid gray (unknown) --
    next to its name, instead of just naming them in plain text with
    nothing on screen to tie a word to a pattern. Each swatch is drawn
    with the exact same primitives _draw_custody_segment uses, so it's
    never at risk of drifting out of sync with what the bars actually
    look like."""
    chip_w, chip_h = 16, 12
    label_color = (170, 170, 180)
    x = x0

    def _chip_and_label(text: str, draw_chip) -> None:
        nonlocal x
        draw_chip(x)
        x += chip_w + 5
        rendered = font.render(text, True, label_color)
        screen.blit(rendered, (x, y0 - 2))
        x += rendered.get_width() + 14

    _chip_and_label(
        "seen",
        lambda cx: pygame.draw.rect(screen, CUSTODY_LEGEND_SAMPLE_COLOR, (cx, y0, chip_w, chip_h)),
    )
    _chip_and_label(
        "assumed",
        lambda cx: _draw_custody_segment(
            screen, cx, cx + chip_w, y0, chip_h, CUSTODY_LEGEND_SAMPLE_COLOR, confirmed=False
        ),
    )
    _chip_and_label(
        "unknown",
        lambda cx: pygame.draw.rect(screen, UNKNOWN_SEGMENT_COLOR, (cx, y0, chip_w, chip_h)),
    )


def draw_question_prompt(screen: pygame.Surface, font: pygame.font.Font) -> None:
    # Top-center, not mid-room: a mid-room panel this opaque would paint
    # directly over whatever player happens to be standing there.
    panel_w, panel_h = 460, 50
    x0 = ROOM_W // 2 - panel_w // 2
    y0 = 40
    panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    pygame.draw.rect(panel, (20, 20, 28, 235), (0, 0, panel_w, panel_h), border_radius=8)
    screen.blit(panel, (x0, y0))
    text = font.render("Who has the ball?  press 1/2/3  U=unknown", True, TEXT_COLOR)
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
    text = font.render("Asking the embodied AI...", True, TEXT_COLOR)
    screen.blit(
        text, (x0 + panel_w // 2 - text.get_width() // 2, y0 + panel_h // 2 - text.get_height() // 2)
    )


def _first_clause(text: str, font: pygame.font.Font, max_w: int) -> str:
    """The first sentence of a narration, further ellipsized if it still
    doesn't fit -- used for the reveal banner's per-camera lines, which
    get one line each, not the full multi-sentence explanation the
    certified/fused result gets below them."""
    clause = text.split(". ", 1)[0].rstrip(".")
    if font.size(clause)[0] <= max_w:
        return clause
    while font.size(f"{clause}...")[0] > max_w and " " in clause:
        clause = clause.rsplit(" ", 1)[0]
    return f"{clause}..."


def draw_reveal_banner(
    screen: pygame.Surface,
    font: pygame.font.Font,
    big_font: pygame.font.Font,
    ground_truth_holder: str,
    hybrid_explanation: str | None = None,
    agent_narrations: list[tuple[str, str, tuple[int, int, int]]] | None = None,
) -> None:
    """Deliberately large and high-contrast: this is the one moment that
    must be unmistakable, not just another small panel among others.

    Also where the embodied AI's own explanation of its answer shows up
    (hybrid_guess()'s "detail" text, computed every round and otherwise
    discarded) -- it grows this same top-center banner downward rather
    than living in its own strip at the bottom of the window, which read
    as too easy to miss or clip on a shorter screen.

    agent_narrations, when given, is one (name, guess, color) triple per
    camera -- each camera's own guess, not yet reconciled, shown above a
    divider from the certified result below it. Mirrors the belief
    panel's "before/after CONCORD" split, on the one screen element
    guaranteed to be read: now every camera is visibly its own
    camera -> belief -> LLM stack, narrating before CONCORD ever
    reconciles anything, not just three numbers feeding one shared
    narrator at the end."""
    panel_w = 620
    x0 = ROOM_W // 2 - panel_w // 2
    y0 = 40
    explanation_lines = (
        _wrap_to_lines(font, hybrid_explanation, panel_w - 40, max_lines=3)
        if hybrid_explanation
        else []
    )
    agent_narrations = agent_narrations or []
    agents_h = (18 * len(agent_narrations) + 10) if agent_narrations else 0
    panel_h = 110 if not explanation_lines else 124 + len(explanation_lines) * 20 + 8
    panel_h += agents_h

    panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    pygame.draw.rect(panel, (15, 60, 30, 245), (0, 0, panel_w, panel_h), border_radius=10)
    pygame.draw.rect(panel, (80, 230, 120), (0, 0, panel_w, panel_h), width=3, border_radius=10)
    screen.blit(panel, (x0, y0))

    title = big_font.render("ROUND OVER", True, (120, 255, 160))
    screen.blit(title, (x0 + panel_w // 2 - title.get_width() // 2, y0 + 10))
    truth_text = f"Ground truth: {ground_truth_holder} had the ball."
    text = font.render(truth_text, True, TEXT_COLOR)
    screen.blit(text, (x0 + panel_w // 2 - text.get_width() // 2, y0 + 50))
    hint = font.render("[space] next round   [1-3] jump to a scenario", True, (190, 190, 190))
    screen.blit(hint, (x0 + panel_w // 2 - hint.get_width() // 2, y0 + 74))

    y = y0 + 98
    if agent_narrations:
        pygame.draw.line(screen, (60, 110, 75), (x0 + 16, y), (x0 + panel_w - 16, y), width=1)
        y += 6
        for name, clause, color in agent_narrations:
            short = _first_clause(clause, font, panel_w - 32 - font.size(f"{name}: ")[0])
            line = font.render(f"{name}: ", True, color)
            screen.blit(line, (x0 + 16, y))
            rest = font.render(short, True, TEXT_COLOR)
            screen.blit(rest, (x0 + 16 + line.get_width(), y))
            y += 18
        y += 4

    if explanation_lines:
        pygame.draw.line(screen, (60, 110, 75), (x0 + 16, y), (x0 + panel_w - 16, y), width=1)
        y += 6
        label = font.render("after CONCORD, embodied AI says:" if agent_narrations else "embodied AI says:", True, (170, 230, 190))
        screen.blit(label, (x0 + 16, y))
        y += 20
        for line in explanation_lines:
            screen.blit(font.render(line, True, TEXT_COLOR), (x0 + 16, y))
            y += 20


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
