"""Multi-agent (IoC) GameSession: 3 independent camera agents, each its
own DetectionStream/BeliefModel, reconciled by belief/concord.py into
one certified answer. merge_consensus_tick is tested in isolation first
(pure function, no pygame/GameSession needed), then a full GameSession
round is played end to end to confirm the wiring doesn't just work in
theory.
"""

import os
import random

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

pygame.init()

from narrator.narrator import Narrator

from game.run_game import PLAYING, GameSession, merge_consensus_tick
from game.scoreboard import Scoreboard


def _ball_seen(t, holder, cam):
    return {"t": t, "source": cam, "type": "ball_seen", "holder": holder, "pos": [0, 0], "conf": 0.9}


def _ball_lost(t, cam, last_holder=None):
    return {"t": t, "source": cam, "type": "ball_lost", "last_holder": last_holder}


def _person_pos(t, pid, cam):
    return {"t": t, "source": cam, "type": "person_pos", "id": pid, "pos": [0, 0]}


def _person_left(t, pid, cam):
    return {"t": t, "source": cam, "type": "person_left_view", "id": pid}


def test_consensus_seen_if_any_single_camera_sees_it():
    # cam1 saw nothing this tick, cam2 saw P1 holding the ball -- the
    # consensus must say "seen", not "lost", because at least one agent
    # genuinely has it in view right now.
    per_cam = [[], [_ball_seen(1.0, "P1", "cam2")], []]
    consensus, ball_seen_now, player_seen_now, last_holder = merge_consensus_tick(
        1.0, per_cam, ["P1", "P2", "P3"], prev_ball_seen=False, prev_player_seen={}, prev_last_holder=None
    )
    assert ball_seen_now is True
    assert any(e["type"] == "ball_seen" for e in consensus)
    assert last_holder == "P1"


def test_consensus_lost_only_fires_once_when_every_camera_stops_seeing_it():
    per_cam = [[], [], []]  # nobody sees it this tick
    consensus, ball_seen_now, _, last_holder = merge_consensus_tick(
        2.0, per_cam, ["P1"], prev_ball_seen=True, prev_player_seen={}, prev_last_holder="P1"
    )
    assert ball_seen_now is False
    lost_events = [e for e in consensus if e["type"] == "ball_lost"]
    assert len(lost_events) == 1
    assert lost_events[0]["last_holder"] == "P1"


def test_consensus_does_not_emit_lost_while_still_unseen():
    # already-lost state (prev_ball_seen=False) and still nobody sees it
    # this tick -- must not re-fire ball_lost every tick forever.
    per_cam = [[], [], []]
    consensus, ball_seen_now, _, _ = merge_consensus_tick(
        3.0, per_cam, [], prev_ball_seen=False, prev_player_seen={}, prev_last_holder=None
    )
    assert ball_seen_now is False
    assert not any(e["type"] == "ball_lost" for e in consensus)


def test_consensus_player_seen_if_any_camera_sees_them():
    per_cam = [[_person_pos(1.0, "P2", "cam1")], [], [_person_left(1.0, "P2", "cam3")]]
    consensus, _, player_seen_now, _ = merge_consensus_tick(
        1.0, per_cam, ["P2"], prev_ball_seen=False, prev_player_seen={"P2": False}, prev_last_holder=None
    )
    assert player_seen_now["P2"] is True
    assert any(e["type"] == "person_pos" and e["id"] == "P2" for e in consensus)
    # no left_view should appear: at least one camera (cam1) still sees P2
    assert not any(e["type"] == "person_left_view" for e in consensus)


def test_consensus_player_left_view_fires_once_when_all_cameras_lose_them():
    consensus, _, player_seen_now, _ = merge_consensus_tick(
        4.0, [[], [], []], ["P2"], prev_ball_seen=False, prev_player_seen={"P2": True}, prev_last_holder=None
    )
    assert player_seen_now["P2"] is False
    assert sum(1 for e in consensus if e["type"] == "person_left_view") == 1


def _play_full_round(seed: int, scenario_key: str | None = None):
    narrator = Narrator(use_llm=False)
    rng = random.Random(seed)
    scoreboard = Scoreboard()
    session = GameSession(rng, narrator, scoreboard)
    if scenario_key:
        session.start_new_round(scenario_key=scenario_key)
    steps = 0
    while session.state == PLAYING and steps < 20000:
        session.step(0.05)
        steps += 1
    session.record_audience_guess("P1")
    session.resolve_guesses()
    return session, scoreboard


def test_game_session_runs_three_independent_agents():
    session, _ = _play_full_round(seed=1)
    assert len(session.beliefs) == 3
    assert len(session.det_streams) == 3
    assert len(session.cameras) == 3
    # each agent only ever observed its own stream
    for i, log in enumerate(session.event_logs):
        assert all(e["source"] == session.det_streams[i].source_id for e in log)


def test_game_session_resolve_guesses_uses_the_fused_belief():
    session, scoreboard = _play_full_round(seed=1)
    assert session.per_agent_queries is not None
    assert len(session.per_agent_queries) == 3
    assert set(session.automated_guesses.keys()) == {"hybrid"}
    summary = {row["guesser"]: row for row in scoreboard.summary()}
    assert summary["audience"]["total"] == 1
    assert summary["hybrid"]["total"] == 1


def test_game_session_narrates_each_agent_independently():
    # each camera is now its own camera -> belief -> LLM stack: it gets
    # its own narration of its own (unreconciled) belief query, not just
    # a number, and never the fused/certified one -- scoring is untouched,
    # these are purely illustrative, never a 4th scored guesser.
    session, _ = _play_full_round(seed=1)
    assert session.per_agent_narrations is not None
    assert len(session.per_agent_narrations) == 3
    for narration, query in zip(session.per_agent_narrations, session.per_agent_queries):
        assert narration["guess"] in {"P1", "P2", "P3", "UNKNOWN"}
        assert narration["guess"] == query.top_holder  # template backend always defers to the belief top
        assert isinstance(narration["detail"], str) and narration["detail"]
    assert set(session.automated_guesses.keys()) == {"hybrid"}  # unchanged: still audience vs. one robot


def test_game_session_consensus_event_log_is_never_fed_to_a_belief_model():
    # the merged/consensus event_log is for the custody timeline and
    # rendering only -- each belief model must only ever have observed
    # its own camera's raw events, never a "consensus" one.
    session, _ = _play_full_round(seed=1)
    assert any(e.get("source") == "consensus" for e in session.event_log)
    for log in session.event_logs:
        assert all(e.get("source") != "consensus" for e in log)


def test_game_session_runs_across_every_playable_scenario():
    from game.round import PLAYABLE_SCENARIO_KEYS

    for key in PLAYABLE_SCENARIO_KEYS:
        session, _ = _play_full_round(seed=3, scenario_key=key)
        assert session.automated_guesses is not None
        assert session.ground_truth_holder is not None
