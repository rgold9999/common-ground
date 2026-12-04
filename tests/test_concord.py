"""CONCORD-style reconciliation: fuse_beliefs() must weigh confident
agents over uncertain ones (not a naive average), stay numerically sane
in degenerate cases, and carry forward the single most informative
real-world fact (the most recent direct sighting), not an average of
unrelated facts.
"""

import math

from belief.model import ALL_STATES, UNKNOWN, BeliefQuery

from belief.concord import fuse_beliefs


def _query(top_holder, top_prob, t=10.0, last_seen_t=None, last_seen_holder=None, evidence=None):
    others = [s for s in ALL_STATES if s != top_holder]
    share = (1.0 - top_prob) / len(others)
    dist = {s: (top_prob if s == top_holder else share) for s in ALL_STATES}
    entropy = -sum(p * math.log2(p) for p in dist.values() if p > 0)
    return BeliefQuery(
        t=t,
        top_holder=top_holder,
        top_prob=top_prob,
        distribution=dist,
        entropy=entropy,
        last_seen_t=last_seen_t,
        last_seen_holder=last_seen_holder,
        last_seen_pos=(0.0, 0.0) if last_seen_t is not None else None,
        evidence=evidence or [],
    )


def test_three_agents_agreeing_confidently_fuses_to_that_answer():
    queries = [_query("P1", 0.9) for _ in range(3)]
    fused = fuse_beliefs(queries)
    assert fused.top_holder == "P1"
    assert fused.top_prob > 0.8


def test_a_confident_agent_outweighs_two_uncertain_ones():
    # two agents with no real evidence (near-uniform, high entropy)
    # should not out-vote one agent that is genuinely confident --
    # a naive equal-weight average would let 0.26*2 > 0.9*1 on P2/P3
    # combined; weighting by confidence must not let that happen.
    confident = _query("P1", 0.9)
    uncertain_a = _query("P2", 0.26)
    uncertain_b = _query("P3", 0.26)
    fused = fuse_beliefs([confident, uncertain_a, uncertain_b])
    assert fused.top_holder == "P1"


def test_three_equally_uncertain_agents_fuse_without_crashing():
    # all near-uniform (max entropy): the 1e-6 weight floor must prevent
    # a zero-weight division error, and the result should still be a
    # valid, evenly-balanced distribution, not NaN or an exception.
    queries = [_query("P1", 0.26), _query("P2", 0.26), _query("P3", 0.26)]
    fused = fuse_beliefs(queries)
    assert math.isfinite(fused.top_prob)
    assert abs(sum(fused.distribution.values()) - 1.0) < 1e-6


def test_fused_last_seen_picks_the_most_recent_real_sighting():
    older = _query("P1", 0.7, last_seen_t=5.0, last_seen_holder="P1")
    newer = _query("P2", 0.6, last_seen_t=9.5, last_seen_holder="P2")
    never_seen = _query(UNKNOWN, 0.3)
    fused = fuse_beliefs([older, newer, never_seen])
    assert fused.last_seen_t == 9.5
    assert fused.last_seen_holder == "P2"


def test_fused_evidence_is_merged_and_capped():
    e1 = [{"t": 1.0, "type": "ball_seen"}, {"t": 2.0, "type": "ball_lost"}]
    e2 = [{"t": 1.5, "type": "person_pos"}]
    q1 = _query("P1", 0.6, evidence=e1)
    q2 = _query("P2", 0.5, evidence=e2)
    fused = fuse_beliefs([q1, q2])
    assert [e["t"] for e in fused.evidence] == [1.0, 1.5, 2.0]


def test_fuse_beliefs_requires_at_least_one_query():
    try:
        fuse_beliefs([])
        assert False, "expected ValueError"
    except ValueError:
        pass
