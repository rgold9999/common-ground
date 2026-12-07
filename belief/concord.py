"""CONCORD-style reconciliation: combine several independent agents'
belief distributions into one certified, shared belief.

Named after the "Internet of Cognition" project's own protocols
(ACCORD: agree on shared terms before work begins; CONCORD: reconcile
conflicting-but-individually-valid outputs into one certified decision)
-- https://github.com/ioc-project. ACCORD has no separate mechanic here:
every agent already shares the same code, the same player vocabulary
(P1/P2/P3/UNKNOWN) and the same definition of "holding the ball", so
there is nothing to negotiate before the round starts. CONCORD is the
real work, and it stays math, not vibes: agents are reconciled by a
deterministic, confidence-weighted fusion of their distributions, never
by an LLM vote or a free-text negotiation. This is the same "math
decides, the LLM only narrates" boundary belief/model.py and
narrator/ already hold everywhere else in this project -- the fused
result below is handed to the exact same guess_all()/hybrid_guess()
pipeline a single agent's BeliefQuery would be, so it is narrated the
same way, never invented.
"""

from __future__ import annotations

import math

from belief.model import BeliefQuery


def fuse_beliefs(queries: list[BeliefQuery]) -> BeliefQuery:
    """Confidence-weighted fusion, not a naive average: a confident
    agent (low entropy -- its distribution is peaked on one state)
    counts for more than an agent that currently has no idea (entropy
    near the maximum, i.e. close to uniform across all states). An
    agent whose camera cannot currently see anything still has a say,
    just a small one, exactly the "silent failure" a naive equal-weight
    merge would be prone to: one confidently-wrong agent should not be
    out-voted by two agents who are honestly just guessing.
    """
    if not queries:
        raise ValueError("fuse_beliefs needs at least one query")

    states = list(queries[0].distribution.keys())
    max_entropy = math.log2(len(states)) if len(states) > 1 else 1.0
    # + a small floor so three totally-uncertain agents (all near max
    # entropy) still fuse to a defined, evenly-split result instead of a
    # zero-weight division error.
    weights = [max(0.0, 1.0 - (q.entropy / max_entropy)) + 1e-6 for q in queries]
    total_weight = sum(weights)

    fused_dist = {
        s: sum(w * q.distribution.get(s, 0.0) for w, q in zip(weights, queries)) / total_weight
        for s in states
    }
    top_holder = max(fused_dist, key=fused_dist.get)
    top_prob = fused_dist[top_holder]
    entropy = -sum(p * math.log2(p) for p in fused_dist.values() if p > 0)

    # "last direct sighting" on the certified result is whichever
    # agent's own camera saw the ball most recently -- the single most
    # informative real-world fact among the three, not a fusion of
    # positions that would mean nothing physically.
    sighted = [q for q in queries if q.last_seen_t is not None]
    most_recent = max(sighted, key=lambda q: q.last_seen_t, default=None)

    merged_evidence = sorted(
        (e for q in queries for e in q.evidence),
        key=lambda e: e.get("t", 0.0),
    )[-8:]

    return BeliefQuery(
        t=max(q.t for q in queries),
        top_holder=top_holder,
        top_prob=top_prob,
        distribution=fused_dist,
        entropy=entropy,
        last_seen_t=most_recent.last_seen_t if most_recent else None,
        last_seen_holder=most_recent.last_seen_holder if most_recent else None,
        last_seen_pos=most_recent.last_seen_pos if most_recent else None,
        last_seen_conf=most_recent.last_seen_conf if most_recent else None,
        last_seen_source=most_recent.last_seen_source if most_recent else None,
        evidence=merged_evidence,
    )
