from sim.entities import Camera

from perception.geometry import circle_blocks_segment, in_fov, rect_blocks_segment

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
