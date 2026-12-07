"""Pygame drawing for the room, players, ball, occluders, and camera cone.

This module only draws; it never decides what is "visible" to the camera
(that is perception's job, milestone M2). Everything drawn here is ground
truth, which is why the ground-truth overlay toggle exists: to make clear,
during development, that this view is not what the camera would actually see.
"""

from __future__ import annotations

import math

import pygame

from sim.config import (
    BALL_COLOR,
    BALL_RADIUS,
    CAMERA_FACING_DEG,
    CAMERA_FOV_DEG,
    CAMERA_POS,
    CAMERA_RANGE,
    OCCLUDER_COLOR,
    OCCLUDERS,
    PLAYER_COLORS,
    PLAYER_RADIUS,
    ROOM_BG_COLOR,
    ROOM_H,
    ROOM_W,
)
from sim.entities import BallState, Camera, WorldSnapshot

from perception.geometry import occluder_shadow_polygon

HUD_COLOR = (220, 220, 220)
HUD_BG = (0, 0, 0)


GRID_COLOR = (36, 36, 46)
GRID_SPACING_PX = 100


def draw_room(screen: pygame.Surface) -> None:
    screen.fill(ROOM_BG_COLOR)
    pygame.draw.rect(screen, (60, 60, 70), (0, 0, ROOM_W, ROOM_H), width=2)


def draw_floor_grid(screen: pygame.Surface) -> None:
    """A faint floor grid so players/props read as standing on a surface
    instead of floating in a flat void."""
    for x in range(0, ROOM_W + 1, GRID_SPACING_PX):
        pygame.draw.line(screen, GRID_COLOR, (x, 0), (x, ROOM_H), width=1)
    for y in range(0, ROOM_H + 1, GRID_SPACING_PX):
        pygame.draw.line(screen, GRID_COLOR, (0, y), (ROOM_W, y), width=1)


def draw_occluders(screen: pygame.Surface, font: pygame.font.Font) -> None:
    """Drawn as round pillars (an ellipse inscribed in the occluder's
    rect, plus a lighter highlight arc for a cylindrical look), even
    though the occlusion math underneath (perception.geometry) still
    uses the rect's own straight edges/corners -- a real round pillar's
    silhouette from any single viewpoint is actually very close to its
    bounding rect's edges, so this is a cosmetic-only change; nothing
    about line_of_sight_clear or the occluder_shadow_polygon illustration
    changes."""
    for occ in OCCLUDERS:
        x, y, w, h = occ["rect"]
        rect = (x, y, w, h)
        pygame.draw.ellipse(screen, OCCLUDER_COLOR, rect)
        highlight = tuple(min(255, c + 35) for c in OCCLUDER_COLOR)
        pygame.draw.ellipse(screen, highlight, (x + w * 0.18, y + h * 0.14, w * 0.5, h * 0.3))
        pygame.draw.ellipse(screen, (45, 45, 52), rect, width=2)
        label = font.render(f"{occ['name']} (blocks the camera's view)", True, (200, 200, 200))
        # pillar_2/pillar_3 sit near the room's left/right edges (that's
        # the point -- they're each close to cam3/cam2), so a label
        # centered on the rect like the original pillar's can run off the
        # room entirely; clamp it to stay fully on screen instead.
        label_x = x + w / 2 - label.get_width() / 2
        label_x = max(4, min(label_x, ROOM_W - label.get_width() - 4))
        screen.blit(label, (label_x, y + h + 4))


def draw_camera_cone(
    screen: pygame.Surface,
    camera: Camera | None = None,
    color: tuple[int, int, int] = (255, 255, 255),
    font: pygame.font.Font | None = None,
    label: str | None = None,
) -> None:
    """Draws one camera's FOV cone and a small camera glyph at its
    position, oriented toward facing_deg. Defaults to the single fixed
    sim.config camera (every pre-multi-agent call site passes neither
    argument); the game passes one of sim.config.MULTI_CAMERAS, in a
    distinct color per agent, via draw_multi_camera_cones below.

    label (e.g. "1"), drawn only when both font and label are given,
    tags the glyph with a short number so it can be matched to that same
    camera's row in the sidebar (chain-of-custody, belief panel)."""
    if camera is None:
        cx, cy = CAMERA_POS
        facing_deg, fov_deg, cam_range = CAMERA_FACING_DEG, CAMERA_FOV_DEG, CAMERA_RANGE
    else:
        cx, cy = camera.pos
        facing_deg, fov_deg, cam_range = camera.facing_deg, camera.fov_deg, camera.range

    half_fov = fov_deg / 2.0
    n_segments = 24
    points = [(cx, cy)]
    for i in range(n_segments + 1):
        frac = i / n_segments
        angle_deg = (facing_deg - half_fov) + frac * fov_deg
        rad = math.radians(angle_deg)
        points.append((cx + cam_range * math.cos(rad), cy + cam_range * math.sin(rad)))

    cone_surface = pygame.Surface((ROOM_W, ROOM_H), pygame.SRCALPHA)
    pygame.draw.polygon(cone_surface, (*color, 30), points)
    screen.blit(cone_surface, (0, 0))
    _draw_camera_glyph(screen, (cx, cy), facing_deg, color, font, label)


def _draw_camera_glyph(
    screen: pygame.Surface,
    pos: tuple[float, float],
    facing_deg: float,
    color: tuple[int, int, int],
    font: pygame.font.Font | None = None,
    label: str | None = None,
) -> None:
    """A small top-down camera icon -- a dark body box with a colored
    outline, plus a colored lens wedge pointing at facing_deg so the
    viewing direction is readable at a glance, not just inferable from
    the (much fainter) FOV cone. Replaces the old plain colored dot,
    which gave no visual sense that this was a camera at all.

    The optional number badge sits behind the body (opposite the lens),
    so it never overlaps the wedge regardless of which way the camera
    faces."""
    cx, cy = pos
    rad = math.radians(facing_deg)
    fx, fy = math.cos(rad), math.sin(rad)  # forward unit vector
    px, py = -fy, fx  # perpendicular (left) unit vector

    body_half_w, body_half_l = 6.0, 5.0
    body_pts = [
        (cx - fx * body_half_l + px * body_half_w, cy - fy * body_half_l + py * body_half_w),
        (cx - fx * body_half_l - px * body_half_w, cy - fy * body_half_l - py * body_half_w),
        (cx + fx * body_half_l - px * body_half_w, cy + fy * body_half_l - py * body_half_w),
        (cx + fx * body_half_l + px * body_half_w, cy + fy * body_half_l + py * body_half_w),
    ]
    pygame.draw.polygon(screen, (25, 25, 30), body_pts)
    pygame.draw.polygon(screen, color, body_pts, width=2)

    lens_len, lens_half_w = 11.0, 5.0
    tip = (cx + fx * (body_half_l + lens_len), cy + fy * (body_half_l + lens_len))
    base_l = (cx + fx * body_half_l + px * lens_half_w, cy + fy * body_half_l + py * lens_half_w)
    base_r = (cx + fx * body_half_l - px * lens_half_w, cy + fy * body_half_l - py * lens_half_w)
    pygame.draw.polygon(screen, color, [tip, base_l, base_r])
    pygame.draw.circle(screen, (15, 15, 20), (int(tip[0]), int(tip[1])), 3)

    if font is not None and label is not None:
        badge_dist = body_half_l + 9.0
        bx, by = cx - fx * badge_dist, cy - fy * badge_dist
        # cam1 sits right on the top wall facing straight down, so
        # "behind" (straight up) would place the badge off-window entirely;
        # clamp to stay fully inside the room for every camera position.
        badge_r = 8
        bx = max(badge_r, min(bx, ROOM_W - badge_r))
        by = max(badge_r, min(by, ROOM_H - badge_r))
        pygame.draw.circle(screen, (20, 20, 24), (int(bx), int(by)), 8)
        pygame.draw.circle(screen, color, (int(bx), int(by)), 8, width=1)
        text = font.render(label, True, color)
        screen.blit(text, (bx - text.get_width() / 2, by - text.get_height() / 2))


def draw_multi_camera_cones(
    screen: pygame.Surface,
    cameras: list[Camera],
    colors: list[tuple[int, int, int]],
    font: pygame.font.Font | None = None,
    labels: list[str] | None = None,
) -> None:
    """One draw_camera_cone call per independent agent, each in its own
    color, so a live audience can see at a glance that there are several
    distinct vantage points, not one -- the visual counterpart to
    belief/concord.py reconciling their separate beliefs."""
    labels = labels if labels is not None else [None] * len(cameras)
    for camera, color, label in zip(cameras, colors, labels):
        draw_camera_cone(screen, camera, color, font=font, label=label)


def draw_camera_shadow(screen: pygame.Surface, font: pygame.font.Font) -> None:
    """The original pillar's permanent blind spot from the camera's one
    fixed position (sim.config.CAMERA_POS never moves) -- the exact
    region perception.geometry.line_of_sight_clear already treats as
    blocked for every scenario, drawn here so it reads as a real shape
    on screen instead of an invisible rule you have to be told about.
    Only called for scenarios that opt in (Scenario.show_camera_shadow);
    every existing scenario leaves this off, so nothing about them
    changes.

    Deliberately filtered to the occluder named "pillar": pillar_2 and
    pillar_3 (added for cam2/cam3's own blind spots) were only verified
    against those two cameras, not CAMERA_POS, and occluder_shadow_polygon
    assumes its occluder sits in the given camera's forward cone -- true
    for "pillar" by design, not guaranteed for the other two here."""
    for occ in OCCLUDERS:
        if occ["name"] != "pillar":
            continue
        poly = occluder_shadow_polygon(CAMERA_POS, occ["rect"], float(ROOM_H))
        shadow_surface = pygame.Surface((ROOM_W, ROOM_H), pygame.SRCALPHA)
        pygame.draw.polygon(shadow_surface, (200, 40, 40, 70), poly)
        screen.blit(shadow_surface, (0, 0))

        cx = sum(p[0] for p in poly) / len(poly)
        cy = sum(p[1] for p in poly) / len(poly)
        label = font.render("camera can't see here", True, (255, 170, 170))
        screen.blit(label, (cx - label.get_width() / 2, cy - label.get_height() / 2))


def draw_players(screen: pygame.Surface, snap: WorldSnapshot, font: pygame.font.Font) -> None:
    """Draws each player as a small person (head + body) rather than a
    flat disc. The body stays exactly at the player's logical position --
    that's also where a held ball renders, and where perception/occlusion
    geometry is computed from -- so a tiny head above it, and the id label
    below it, are purely cosmetic and never collide with the ball."""
    for pid, player in snap.players.items():
        x, y = int(player.pos[0]), int(player.pos[1])
        color = PLAYER_COLORS.get(pid, (200, 200, 200))

        pygame.draw.circle(screen, color, (x, y), PLAYER_RADIUS)
        head_radius = PLAYER_RADIUS // 2 + 1
        head_y = y - PLAYER_RADIUS - head_radius + 3
        pygame.draw.circle(screen, color, (x, head_y), head_radius)

        label = font.render(pid, True, (235, 235, 235))
        label_x = x - label.get_width() // 2
        label_y = y + PLAYER_RADIUS + 4
        badge = pygame.Surface((label.get_width() + 6, label.get_height() + 2), pygame.SRCALPHA)
        pygame.draw.rect(badge, (0, 0, 0, 160), badge.get_rect(), border_radius=3)
        screen.blit(badge, (label_x - 3, label_y - 1))
        screen.blit(label, (label_x, label_y))


def draw_ball(screen: pygame.Surface, snap: WorldSnapshot) -> None:
    """Draws the ball's ground-truth state. A concealed ball is still
    drawn (this is the ground-truth view, not perception's), but
    hollow/dim to make clear at a glance that nobody can currently see it."""
    x, y = int(snap.ball.pos[0]), int(snap.ball.pos[1])
    if snap.ball.state == BallState.HELD_CONCEALED:
        pygame.draw.circle(screen, BALL_COLOR, (x, y), BALL_RADIUS, width=2)
    else:
        pygame.draw.circle(screen, BALL_COLOR, (x, y), BALL_RADIUS)


# Deliberately NOT green/red: those are too close to P3's and P1's own
# body colors (sim.config.PLAYER_COLORS), so a detection ring in those
# colors reads as "which player" instead of "detected or not." White/
# orange don't collide with any player's identity color.
DETECTED_RING_COLOR = (255, 255, 255)
UNDETECTED_RING_COLOR = (255, 140, 0)


def draw_detection_rings(
    screen: pygame.Surface,
    snap: WorldSnapshot,
    player_detected: dict[str, bool],
    ball_detected: bool,
    hide_undetected_ball: bool = False,
) -> None:
    """Draw a ring around each player/the ball showing what the virtual
    camera currently reports as detected (green) vs not (red). This is
    perception's view, separate from the ground-truth circles/positions
    drawn underneath, which are always the true state.

    hide_undetected_ball skips the ball's ring entirely when it isn't
    currently detected, instead of drawing a red one at its true position --
    used by the game (where drawing anything at all there would give away
    ground truth to whoever is trying to guess), never by the dev viewer
    (where seeing ground truth next to perception's view is the point).
    """
    for pid, player in snap.players.items():
        x, y = int(player.pos[0]), int(player.pos[1])
        color = DETECTED_RING_COLOR if player_detected.get(pid) else UNDETECTED_RING_COLOR
        pygame.draw.circle(screen, color, (x, y), PLAYER_RADIUS + 5, width=2)

    if ball_detected or not hide_undetected_ball:
        bx, by = int(snap.ball.pos[0]), int(snap.ball.pos[1])
        ball_color = DETECTED_RING_COLOR if ball_detected else UNDETECTED_RING_COLOR
        pygame.draw.circle(screen, ball_color, (bx, by), BALL_RADIUS + 5, width=2)


BELIEF_PANEL_COLOR = (40, 40, 52)
BELIEF_BAR_BG = (60, 60, 75)


def draw_legend(screen: pygame.Surface, font: pygame.font.Font, x0: int, y0: int) -> None:
    """Always-visible key: which color/label is which player or prop, so
    nobody has to memorize or guess it mid-game."""
    panel_w, panel_h = 280, 136
    panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    pygame.draw.rect(panel, (*BELIEF_PANEL_COLOR, 220), (0, 0, panel_w, panel_h), border_radius=6)
    screen.blit(panel, (x0, y0))

    title = font.render("who's who", True, HUD_COLOR)
    screen.blit(title, (x0 + 8, y0 + 6))

    entries = [("P1", PLAYER_COLORS["P1"]), ("P2", PLAYER_COLORS["P2"]), ("P3", PLAYER_COLORS["P3"])]
    y = y0 + 28
    for label, color in entries:
        pygame.draw.circle(screen, color, (x0 + 16, y + 8), 8)
        text = font.render(f"player {label}", True, HUD_COLOR)
        screen.blit(text, (x0 + 32, y))
        y += 18
    pygame.draw.rect(screen, OCCLUDER_COLOR, (x0 + 8, y, 16, 16), border_radius=3)
    text = font.render("pillar (blocks camera)", True, HUD_COLOR)
    screen.blit(text, (x0 + 32, y))
    y += 22
    pygame.draw.circle(screen, DETECTED_RING_COLOR, (x0 + 16, y + 8), 8, width=2)
    pygame.draw.circle(screen, UNDETECTED_RING_COLOR, (x0 + 36, y + 8), 8, width=2)
    text = font.render("seen / not seen now", True, HUD_COLOR)
    screen.blit(text, (x0 + 54, y))


def draw_belief_panel(
    screen: pygame.Surface,
    font: pygame.font.Font,
    distribution: dict,
    top_holder: str,
    top_prob: float,
    entropy: float,
    x0: int | None = None,
    y0: int = 10,
    reveal: bool = True,
    agent_summaries: list[tuple[str, str, float, tuple[int, int, int]]] | None = None,
) -> None:
    """The belief model's probability bars -- a plain Bayesian tracker
    computed entirely in code (belief/model.py) from camera detections
    alone. It has no access to the LLM and no access to ground truth;
    nothing here is an LLM guess. Labeled "video analytics" on screen
    (not "the belief") because that's literally what this layer is: the
    same math-over-detections category of thing already deployed in
    commercial camera analytics today, no LLM required or used.

    Defaults to the dev viewer's top-right-of-the-room position; the game UI passes an explicit
    sidebar position instead.

    reveal=False masks the numbers (panel/subtitle still draw, so the
    sidebar layout doesn't jump) -- the game passes this before the
    audience's guess is locked in, so nobody can just read the answer
    off the live bars instead of actually guessing. Always True for the
    dev viewer, which has no audience guess to protect.

    agent_summaries, when given, is one (name, guess, prob, color) tuple
    per independent camera agent (see belief/concord.py), color matching
    that camera's FOV cone/glyph (sim.config.AGENT_CAMERA_COLORS) so a
    row here can be matched back to a specific camera in the room. Shown
    under a "before CONCORD" header; the certified/fused result below it
    gets its own "after CONCORD" header, tagged "(agreed)" or
    "(reconciled)" depending on whether the agents actually disagreed --
    so agreement is visibly a real finding each round, not just assumed.
    None (the dev viewer's single-camera case) keeps the original
    single-"guess:"-line layout unchanged.
    """
    panel_w = 280
    panel_h = 236 if agent_summaries else 166
    if x0 is None:
        x0 = ROOM_W - panel_w - 10
    panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    pygame.draw.rect(panel, (*BELIEF_PANEL_COLOR, 220), (0, 0, panel_w, panel_h), border_radius=6)
    screen.blit(panel, (x0, y0))

    # "(cam+LLM)" -- not just "(3 cameras)" -- because each agent is a full
    # camera -> belief -> LLM stack now (its own narration, see
    # game/renderer.py's reveal banner), not just a probability number.
    subtitle_text = "before CONCORD (cam+LLM)" if agent_summaries else "video analytics: cam+math"
    subtitle = font.render(subtitle_text, True, (170, 200, 255))
    screen.blit(subtitle, (x0 + 8, y0 + 6))

    if not reveal:
        hidden = font.render("locked until you guess", True, (150, 150, 160))
        screen.blit(hidden, (x0 + 8, y0 + 30))
        return

    bar_x = x0 + 8
    bar_w = panel_w - 100
    bar_h = 16
    # UNKNOWN is a real, regularly-hit value for top_holder (whenever
    # nobody is confidently believed to have it) -- abbreviated here too,
    # not just on the bars below, since "guess: UNKNOWN (0.60)  H=1.10"
    # is wider than this panel and was silently overflowing before this
    # was caught.
    short_label = {"P1": "P1", "P2": "P2", "P3": "P3", "UNKNOWN": "UNK"}

    if agent_summaries:
        y = y0 + 26
        for name, guess, prob, color in agent_summaries:
            pygame.draw.circle(screen, color, (x0 + 11, y + 7), 4)
            line = font.render(
                f"{name} → {short_label.get(guess, guess)} ({prob:.2f})", True, HUD_COLOR
            )
            screen.blit(line, (x0 + 20, y))
            y += 18
        pygame.draw.line(screen, (90, 90, 100), (x0 + 8, y + 2), (x0 + panel_w - 8, y + 2), width=1)
        y += 10
        agreed = len({guess for _, guess, _, _ in agent_summaries}) == 1
        after_header = font.render(
            f"after CONCORD ({'agreed' if agreed else 'reconciled'})",
            True,
            (170, 230, 190) if agreed else (255, 200, 140),
        )
        screen.blit(after_header, (x0 + 8, y))
        y += 18
        certified = font.render(
            f"cert: {short_label.get(top_holder, top_holder)} ({top_prob:.2f})  H={entropy:.2f}",
            True,
            HUD_COLOR,
        )
        screen.blit(certified, (x0 + 8, y))
        y += 24
    else:
        title = font.render(
            f"guess: {short_label.get(top_holder, top_holder)} ({top_prob:.2f})  H={entropy:.2f}",
            True,
            HUD_COLOR,
        )
        screen.blit(title, (x0 + 8, y0 + 24))
        y = y0 + 48

    for state in ["P1", "P2", "P3", "UNKNOWN"]:
        p = distribution.get(state, 0.0)
        color = PLAYER_COLORS.get(state, (160, 160, 160))
        pygame.draw.rect(screen, BELIEF_BAR_BG, (bar_x, y, bar_w, bar_h))
        pygame.draw.rect(screen, color, (bar_x, y, int(bar_w * p), bar_h))
        label = font.render(f"{short_label[state]} {p:.2f}", True, HUD_COLOR)
        screen.blit(label, (bar_x + bar_w + 4, y - 2))
        y += bar_h + 6


def draw_hud(
    screen: pygame.Surface,
    font: pygame.font.Font,
    scenario_name: str,
    t: float,
    duration: float,
    paused: bool,
    overlay_on: bool,
    ground_truth_overlay_lines: list[str],
) -> None:
    lines = [
        f"scenario: {scenario_name}  t={t:5.1f}s / {duration:.0f}s"
        f"{'  [PAUSED]' if paused else ''}",
        "space=pause  r=restart  1-6=scenario  g=ground-truth overlay",
    ]
    if overlay_on:
        lines.extend(ground_truth_overlay_lines)

    y = 8
    for line in lines:
        surf = font.render(line, True, HUD_COLOR)
        screen.blit(surf, (10, y))
        y += surf.get_height() + 2
