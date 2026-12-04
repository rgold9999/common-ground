from belief.config import BeliefConfig
from belief.model import UNKNOWN, BeliefModel


def _person_pos(t, pid, pos):
    return {"t": t, "source": "cam0", "type": "person_pos", "id": pid, "pos": list(pos)}


def _ball_seen(t, holder, pos, conf=0.9):
    return {"t": t, "source": "cam0", "type": "ball_seen", "holder": holder, "pos": list(pos), "conf": conf}


def _ball_lost(t, last_holder):
    return {"t": t, "source": "cam0", "type": "ball_lost", "last_holder": last_holder}


def test_visible_holder_collapses_distribution():
    model = BeliefModel()
    model.observe(_person_pos(0.0, "P1", (100.0, 100.0)))
    model.observe(_ball_seen(0.0, "P1", (100.0, 100.0)))

    q = model.query()
    assert q.top_holder == "P1"
    assert q.top_prob >= BeliefConfig().collapse_confidence - 1e-9
    assert q.entropy < 0.5  # near-certain, low entropy


def test_occlusion_widens_uncertainty_over_time():
    model = BeliefModel()
    model.observe(_person_pos(0.0, "P1", (100.0, 100.0)))
    model.observe(_ball_seen(0.0, "P1", (100.0, 100.0)))
    entropy_right_after_seen = model.query().entropy

    model.observe(_ball_lost(0.2, "P1"))
    model.step(5.0)  # 4.8s with no fresh evidence

    q = model.query()
    assert q.distribution["P1"] < BeliefConfig().collapse_confidence
    assert q.entropy > entropy_right_after_seen


def test_unreachable_player_stays_near_zero_while_near_one_grows():
    config = BeliefConfig(handoff_reach_px=100.0)
    model = BeliefModel(config)
    model.observe(_person_pos(0.0, "P1", (500.0, 350.0)))
    model.observe(_person_pos(0.0, "P2", (520.0, 350.0)))  # close: within reach
    model.observe(_person_pos(0.0, "P3", (900.0, 350.0)))  # far: ~400px away
    model.observe(_ball_seen(0.0, "P1", (500.0, 350.0)))

    model.observe(_ball_lost(0.2, "P1"))
    model.step(6.0)

    q = model.query()
    assert q.distribution["P3"] < 0.03
    assert q.distribution["P2"] > q.distribution["P3"]


def test_visible_handoff_recollapses_after_uncertainty():
    model = BeliefModel()
    model.observe(_person_pos(0.0, "P1", (100.0, 100.0)))
    model.observe(_person_pos(0.0, "P2", (150.0, 100.0)))
    model.observe(_ball_seen(0.0, "P1", (100.0, 100.0)))
    model.observe(_ball_lost(0.2, "P1"))
    model.step(4.0)
    uncertain_entropy = model.query().entropy
    assert uncertain_entropy > 0.5

    model.observe(_ball_seen(4.2, "P2", (150.0, 100.0)))
    q = model.query()
    assert q.top_holder == "P2"
    assert q.top_prob >= BeliefConfig().collapse_confidence - 1e-9
    assert q.entropy < uncertain_entropy


def test_in_flight_ball_shifts_mass_toward_nearest_player():
    model = BeliefModel()
    model.observe(_person_pos(0.0, "P1", (100.0, 100.0)))
    model.observe(_person_pos(0.0, "P2", (500.0, 100.0)))
    model.observe(_ball_seen(0.0, "P1", (100.0, 100.0)))

    # ball in flight, reported with no holder, close to P2
    model.observe(_ball_seen(0.3, None, (480.0, 100.0)))

    q = model.query()
    assert q.top_holder == "P2"
    assert q.distribution["P2"] > q.distribution["P1"]


def test_query_includes_recent_evidence_and_last_seen_fields():
    model = BeliefModel()
    model.observe(_person_pos(0.0, "P1", (100.0, 100.0)))
    model.observe(_ball_seen(0.0, "P1", (100.0, 100.0)))

    q = model.query()
    assert q.last_seen_holder == "P1"
    assert q.last_seen_t == 0.0
    assert q.last_seen_pos == (100.0, 100.0)
    assert any(e["type"] == "ball_seen" for e in q.evidence)


def test_query_carries_the_raw_detector_confidence_of_the_last_sighting():
    # last_seen_conf is the raw sensor reading, distinct from top_prob
    # (the computed posterior) -- the narrator uses it to cite what the
    # camera actually measured, not just what the math concluded.
    model = BeliefModel()
    model.observe(_ball_seen(0.0, "P1", (100.0, 100.0), conf=0.73))
    assert model.query().last_seen_conf == 0.73


def test_last_seen_conf_defaults_to_none_with_no_evidence():
    assert BeliefModel().query().last_seen_conf is None


def test_starts_uniform_with_no_evidence():
    model = BeliefModel()
    q = model.query()
    assert q.top_holder in [*["P1", "P2", "P3"], UNKNOWN]
    for state, p in q.distribution.items():
        assert abs(p - 0.25) < 1e-9
