from game.timeline import build_custody_segments


def test_simple_single_holder_segment():
    events = [{"t": 0.2, "type": "ball_seen", "holder": "P1", "pos": [0, 0], "conf": 0.9}]
    segments = build_custody_segments(events, end_t=5.0)
    assert len(segments) == 2
    assert segments[0].holder is None and segments[0].start == 0.0 and segments[0].end == 0.2
    assert segments[1].holder == "P1" and segments[1].start == 0.2 and segments[1].end == 5.0


def test_handoff_between_two_holders():
    events = [
        {"t": 0.0, "type": "ball_seen", "holder": "P1", "pos": [0, 0], "conf": 0.9},
        {"t": 3.0, "type": "ball_seen", "holder": "P2", "pos": [0, 0], "conf": 0.9},
    ]
    segments = build_custody_segments(events, end_t=6.0)
    assert [(s.holder, s.start, s.end) for s in segments] == [
        ("P1", 0.0, 3.0),
        ("P2", 3.0, 6.0),
    ]


def test_occlusion_gap_becomes_unknown_segment():
    events = [
        {"t": 0.0, "type": "ball_seen", "holder": "P1", "pos": [0, 0], "conf": 0.9},
        {"t": 2.0, "type": "ball_lost", "last_holder": "P1"},
        {"t": 5.0, "type": "ball_seen", "holder": "P1", "pos": [0, 0], "conf": 0.9},
    ]
    segments = build_custody_segments(events, end_t=7.0)
    assert [(s.holder, s.start, s.end) for s in segments] == [
        ("P1", 0.0, 2.0),
        (None, 2.0, 5.0),
        ("P1", 5.0, 7.0),
    ]
