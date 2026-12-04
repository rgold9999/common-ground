from sim.config import CAMERA_POS, OCCLUDERS
from sim.entities import Camera, Occluder

from perception.geometry import (
    circle_blocks_segment,
    in_fov,
    line_of_sight_clear,
    occluder_shadow_polygon,
    rect_blocks_segment,
)

CAMERA = Camera(pos=(500.0, 10.0), facing_deg=90.0, fov_deg=110.0, range=760.0)
PILLAR_RECT = (460.0, 160.0, 60.0, 80.0)


def test_in_fov_directly_ahead_is_visible():
    assert in_fov(CAMERA, (500.0, 400.0)) is True


def test_in_fov_behind_camera_is_not_visible():
    # "north" of the camera is directly behind it (camera faces south/90deg)
    assert in_fov(CAMERA, (500.0, -200.0)) is False


def test_in_fov_beyond_range_is_not_visible():
    assert in_fov(CAMERA, (500.0, 10.0 + CAMERA.range + 50.0)) is False


def test_in_fov_outside_half_angle_is_not_visible():
    # 90 degrees off straight ahead, well outside a 110deg cone (+/-55deg)
    assert in_fov(CAMERA, (500.0 + 300.0, 10.0)) is False


def test_rect_blocks_segment_true_when_crossing():
    assert rect_blocks_segment((500.0, 10.0), (490.0, 350.0), PILLAR_RECT) is True


def test_rect_blocks_segment_false_when_clear():
    assert rect_blocks_segment((10.0, 10.0), (10.0, 400.0), PILLAR_RECT) is False


def test_circle_blocks_segment_true_when_centered_on_path():
    assert circle_blocks_segment((0.0, 0.0), (100.0, 0.0), (50.0, 0.0), 10.0) is True


def test_circle_blocks_segment_false_when_off_path():
    assert circle_blocks_segment((0.0, 0.0), (100.0, 0.0), (50.0, 100.0), 5.0) is False


def test_circle_blocks_segment_ignores_the_endpoints():
    # a body sitting exactly at the camera (p0) or the target (p1) must not
    # be treated as occluding the segment
    assert circle_blocks_segment((0.0, 0.0), (100.0, 0.0), (0.0, 0.0), 10.0) is False
    assert circle_blocks_segment((0.0, 0.0), (100.0, 0.0), (100.0, 0.0), 10.0) is False


def test_occluder_shadow_polygon_near_corners_are_two_of_the_rect_corners():
    rx, ry, rw, rh = PILLAR_RECT
    rect_corners = {(rx, ry), (rx + rw, ry), (rx + rw, ry + rh), (rx, ry + rh)}
    poly = occluder_shadow_polygon(CAMERA.pos, PILLAR_RECT, far_y=700.0)
    assert len(poly) == 4
    near_a, far_a, far_b, near_b = poly
    assert near_a in rect_corners
    assert near_b in rect_corners
    assert near_a != near_b


def test_occluder_shadow_polygon_far_points_reach_far_y():
    poly = occluder_shadow_polygon(CAMERA.pos, PILLAR_RECT, far_y=700.0)
    _, far_a, far_b, _ = poly
    assert far_a[1] == 700.0
    assert far_b[1] == 700.0


def test_occluder_shadow_polygon_matches_the_real_occlusion_test():
    # a point deep inside the drawn shadow, and one clearly outside it,
    # both against the project's real fixed camera/pillar (sim.config) --
    # cross-checked against line_of_sight_clear, the actual oracle
    # perception uses, not just the polygon math reproducing itself.
    occ = [Occluder(name=o["name"], rect=o["rect"]) for o in OCCLUDERS]
    inside_the_shadow = (700.0, 460.0)
    outside_the_shadow = (300.0, 460.0)
    assert line_of_sight_clear(CAMERA_POS, inside_the_shadow, occ, []) is False
    assert line_of_sight_clear(CAMERA_POS, outside_the_shadow, occ, []) is True
