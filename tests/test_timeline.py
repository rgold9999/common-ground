from belief.model import UNKNOWN
from game.timeline import build_custody_segments, build_custody_segments_with_assumptions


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


def test_assumptions_mark_a_confident_belief_during_a_gap_as_unconfirmed():
    # the camera loses the ball at t=2 while it's with P1; the belief
    # model keeps leaning confidently toward P2 (say, the ball is mid-
    # flight toward P2) for the whole gap, then the camera reacquires it
    # with P2 at t=5
    events = [
        {"t": 0.0, "type": "ball_seen", "holder": "P1", "pos": [0, 0], "conf": 0.9},
        {"t": 2.0, "type": "ball_lost", "last_holder": "P1"},
        {"t": 5.0, "type": "ball_seen", "holder": "P2", "pos": [0, 0], "conf": 0.9},
    ]
    belief_history = [(t, "P2", 0.8) for t in (2.1, 3.0, 4.0, 4.9)]
    segments = build_custody_segments_with_assumptions(events, belief_history, end_t=7.0)
    assert [(s.holder, s.start, s.end, s.confirmed) for s in segments] == [
        ("P1", 0.0, 2.0, True),
        ("P2", 2.0, 5.0, False),
        ("P2", 5.0, 7.0, True),
    ]


def test_assumptions_leave_genuine_uncertainty_as_unknown():
    events = [
        {"t": 0.0, "type": "ball_seen", "holder": "P1", "pos": [0, 0], "conf": 0.9},
        {"t": 2.0, "type": "ball_lost", "last_holder": "P1"},
        {"t": 5.0, "type": "ball_seen", "holder": "P1", "pos": [0, 0], "conf": 0.9},
    ]
    # belief never settles on anyone during the gap -- stays near-uniform
    belief_history = [(t, UNKNOWN, 0.25) for t in (2.1, 3.0, 4.0, 4.9)]
    segments = build_custody_segments_with_assumptions(events, belief_history, end_t=7.0)
    assert [(s.holder, s.start, s.end, s.confirmed) for s in segments] == [
        ("P1", 0.0, 2.0, True),
        (None, 2.0, 5.0, False),
        ("P1", 5.0, 7.0, True),
    ]


def test_assumptions_split_a_gap_when_the_belief_changes_its_mind():
    events = [
        {"t": 0.0, "type": "ball_seen", "holder": "P1", "pos": [0, 0], "conf": 0.9},
        {"t": 2.0, "type": "ball_lost", "last_holder": "P1"},
        {"t": 6.0, "type": "ball_seen", "holder": "P3", "pos": [0, 0], "conf": 0.9},
    ]
    belief_history = [
        (2.1, "P1", 0.5), (2.5, "P1", 0.45),
        (3.5, "P2", 0.4), (4.0, "P2", 0.42),
        (4.5, "P3", 0.5), (5.9, "P3", 0.55),
    ]
    segments = build_custody_segments_with_assumptions(events, belief_history, end_t=7.0)
    assert [(s.holder, s.start, s.end, s.confirmed) for s in segments] == [
        ("P1", 0.0, 2.0, True),
        ("P1", 2.0, 3.5, False),
        ("P2", 3.5, 4.5, False),
        ("P3", 4.5, 6.0, False),
        ("P3", 6.0, 7.0, True),
    ]


def test_assumptions_with_no_history_falls_back_to_plain_segments():
    events = [
        {"t": 0.0, "type": "ball_seen", "holder": "P1", "pos": [0, 0], "conf": 0.9},
        {"t": 2.0, "type": "ball_lost", "last_holder": "P1"},
    ]
    segments = build_custody_segments_with_assumptions(events, [], end_t=4.0)
    assert [(s.holder, s.start, s.end) for s in segments] == [
        ("P1", 0.0, 2.0),
        (None, 2.0, 4.0),
    ]
