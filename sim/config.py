"""Shared constants for the room, players, camera, and occluders.

Positions are in pixels in a top-down room of size ROOM_W x ROOM_H.
"""

ROOM_W = 1000
ROOM_H = 700

FPS = 60

PLAYER_IDS = ["P1", "P2", "P3"]
PLAYER_RADIUS = 18
BALL_RADIUS = 8

PLAYER_COLORS = {
    "P1": (230, 90, 90),
    "P2": (90, 180, 230),
    "P3": (120, 210, 120),
}
BALL_COLOR = (240, 200, 60)
OCCLUDER_COLOR = (90, 90, 100)
ROOM_BG_COLOR = (24, 24, 32)
CAMERA_CONE_COLOR = (255, 255, 255, 40)

# Ground truth snapshots are written at this interval (seconds), independent
# of render frame rate, so replay files are a manageable size.
SNAPSHOT_INTERVAL_S = 0.1

# One fixed virtual camera, looking down (south) from near the top wall.
CAMERA_POS = (500, 10)
CAMERA_FACING_DEG = 90.0  # 0 = east, 90 = south (pygame y grows downward)
CAMERA_FOV_DEG = 150.0  # wide enough that scenario 1's triangle is all in view
CAMERA_RANGE = 760.0

# Occluders: axis-aligned rects (x, y, w, h). "pillar" sits at roughly the
# same depth (y) as the walk-behind scenario's crossing path, so it casts a
# short, localized shadow (just its own width) instead of a long perspective
# shadow a pillar near the camera would cast across the far half of the room.
#
# "pillar_2" and "pillar_3" exist so cam2 and cam3 (below) each have their
# own real, geometry-derived blind spot too -- with only "pillar" in the
# room, most of cam2/cam3's view was simply never blocked by anything, so
# all three agents often agreed on everything, which looked like a bug
# ("why do all three cameras show the same number?") but was really just
# an empty room from their vantage points. Both positions were chosen by
# grid-sampling perception.geometry.line_of_sight_clear (see
# scratchpad pillar_explore2.py in STATUS.md's dated notes) for rects that:
# (a) block a real, compact region of the room for their target camera
# (target_new ~150 grid cells, the same order of magnitude as "pillar"'s
# own ~100-170 cells per camera), (b) do NOT introduce any new occlusion
# on cam1's existing verified-clear paths/stations (scenario_simple_passes,
# scenario_fake_pass, scenario_walk_behind, scenario_concealed_ball,
# scenario_exit_reenter all still see exactly what they saw before from
# cam1), and (c) overlap only lightly with the other two cameras' own
# blind spots, so each camera's gap stays its own.
OCCLUDERS = [
    {"name": "pillar", "rect": (630, 310, 60, 80)},
    {"name": "pillar_2", "rect": (900, 390, 80, 60)},
    {"name": "pillar_3", "rect": (60, 300, 60, 80)},
]

# Multi-agent (IoC) setup: 3 independent camera agents, each its own
# VirtualCamera/DetectionStream/BeliefModel, watching the SAME room and
# pillars from a different vantage point -- so each has a genuinely
# different blind spot, not a different room. Positions were chosen by
# grid-sampling
# perception.geometry.line_of_sight_clear for several corner candidates
# and picking three whose shadows are each a compact, clearly distinct
# region (not one camera accidentally shadowing half the room): cam1
# south of the pillar, cam2 a diagonal band from the upper-left corner,
# cam3 to the pillar's lower-right. Range is generous -- bigger than the
# room's own diagonal (~1220px) -- so coverage gaps come from field of
# view and occlusion only, never an arbitrary range cutoff.
MULTI_CAMERA_FOV_DEG = 150.0
MULTI_CAMERA_RANGE = 1300.0
MULTI_CAMERAS = [
    {"name": "cam1", "pos": (500.0, 10.0), "facing_deg": 90.0},
    {"name": "cam2", "pos": (980.0, 680.0), "facing_deg": 215.0},
    {"name": "cam3", "pos": (20.0, 150.0), "facing_deg": 23.0},
]

# One color per agent, in MULTI_CAMERAS order -- pale/washed-out so each
# agent's FOV cone reads as distinct from the other two AND from
# PLAYER_COLORS (P1 red, P2 blue, P3 green); a cone in a player's own
# identity color would misread as "that player's camera". Shared here
# (not just in game/run_game.py, where this used to live) so
# game/renderer.py's per-camera chain-of-custody rows and sim/renderer.py's
# camera glyphs/belief-panel swatches can all reference the exact same
# colors as the cones on screen, without a circular import between
# game.run_game and game.renderer.
AGENT_CAMERA_COLORS = [
    (255, 255, 255),  # cam1
    (170, 170, 255),  # cam2
    (255, 200, 140),  # cam3
]
