from sim.scenarios import scenario_exit_reenter, scenario_simple_passes, scenario_walk_behind

from perception.camera import VirtualCamera
from perception.stream import make_camera


def test_simple_passes_scenario_is_all_visible():
    cam = VirtualCamera(make_camera())
    s = scenario_simple_passes()
    for t in [0.0, 3.25, 7.25, 11.25, 20.0]:
        snap = s.snapshot_at(t)
        visible = cam.visible_players(snap)
        assert all(visible.values()), f"expected all players visible at t={t}, got {visible}"
        assert cam.ball_visible(snap, visible) is True


def test_walk_behind_occludes_p1_partway_then_clears():
    cam = VirtualCamera(make_camera())
    s = scenario_walk_behind()

    visible_at_start = cam.visible_players(s.snapshot_at(0.0))["P1"]
    visible_at_end = cam.visible_players(s.snapshot_at(20.0))["P1"]
    assert visible_at_start is True
    assert visible_at_end is True

    # somewhere during the crossing, the pillar should occlude P1 at least once
    occluded_at_some_point = any(
        cam.visible_players(s.snapshot_at(t))["P1"] is False
        for t in [t / 10 for t in range(50, 110)]  # t in [5.0, 11.0)
    )
    assert occluded_at_some_point


def test_exit_reenter_truly_leaves_and_returns_to_camera_coverage():
    cam = VirtualCamera(make_camera())
    s = scenario_exit_reenter()

    assert cam.visible_players(s.snapshot_at(0.0))["P1"] is True
    assert cam.visible_players(s.snapshot_at(10.0))["P1"] is False
    assert cam.visible_players(s.snapshot_at(s.duration_s))["P1"] is True
