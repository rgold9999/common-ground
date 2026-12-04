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
CONTAINER_COLOR = (150, 110, 70)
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

# Occluders: axis-aligned rects (x, y, w, h). The pillar sits at roughly the
# same depth (y) as the walk-behind scenario's crossing path, so it casts a
# short, localized shadow (just its own width) instead of a long perspective
# shadow a pillar near the camera would cast across the far half of the room.
OCCLUDERS = [
    {"name": "pillar", "rect": (630, 310, 60, 80)},
]

# Props the ball can be hidden inside (scenario 5). Purely visual/narrative:
# perception never checks line-of-sight to these, a hidden ball is simply
# unseeable by definition (sim/scenarios.py ContainerEvent).
CONTAINERS = [
    {"name": "backpack", "pos": (200, 550), "size": 26},
]

# Multi-agent (IoC) setup: 3 independent camera agents, each its own
# VirtualCamera/DetectionStream/BeliefModel, watching the SAME room,
# pillar and backpack from a different vantage point -- so each has a
# genuinely different blind spot cast by the SAME occluder, not a
# different room. Positions were chosen by grid-sampling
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
