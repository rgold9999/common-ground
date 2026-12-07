"""Offline narrator: plain string templates, no network, no LLM.

Used whenever no ANTHROPIC_API_KEY is set, or the LLM call fails for any
reason, so the demo never dies on a network or policy issue. Every number
here is read straight from the belief model's output, never recomputed.
"""

from __future__ import annotations

from belief.model import UNKNOWN, BeliefQuery

from narrator.questions import QuestionType

HIGH_ENTROPY_BITS = 1.0  # ~ equivalent to real uncertainty among 2+ states
RECENT_SIGHTING_S = 0.5  # ~2 perception ticks; within this, treat as "just confirmed"


def _camera_label(source: str | None) -> str:
    """"cam1" (one of several real agents, matching the labels already on
    screen in the belief panel/reveal banner) when known; "The camera"
    only for the single-fixed-camera dev viewer (source "cam0") or a
    hand-built query with no source at all, where naming a single
    internal id would be more confusing, not less."""
    if source and source != "cam0":
        return source[0].upper() + source[1:]
    return "The camera"


def _who(q: BeliefQuery) -> str:
    """Bare "X at Y% confidence" is exactly what the belief panel's bars
    already show -- restating only that number gives the narration zero
    value over just reading the panel. last_seen_t/last_seen_holder are
    already part of BeliefQuery (computed by belief/model.py, never
    invented here), so use them to say *why*, not just repeat *what*."""
    gap = None if q.last_seen_t is None else q.t - q.last_seen_t

    if q.top_holder == UNKNOWN:
        base = (
            f"Unknown right now. Nobody is confidently holding the ball "
            f"(best guess is {q.top_holder} at only {q.top_prob:.0%})."
        )
        if q.last_seen_holder and gap is not None:
            base += (
                f" Last confirmed with {q.last_seen_holder} {gap:.1f}s ago; nobody's been "
                f"reachable enough since to take over with any confidence."
            )
        return base

    base = f"{q.top_holder} most likely has the ball, at {q.top_prob:.0%} confidence."
    if gap is None:
        return base
    if q.last_seen_holder == q.top_holder:
        if gap <= RECENT_SIGHTING_S:
            # "confirmed just now" alone just repeats what a high top_prob
            # already implies -- cite the raw detector reading too: right
            # after a fresh direct sighting (belief/model.py now collapses
            # onto the event's own "conf", not a fixed constant) the two
            # numbers usually match for a single agent's own query. For a
            # fused/CONCORD query they can differ a lot (top_prob reflects
            # all 3 agents reconciled; this is one agent's own instantaneous
            # reading) -- naming which camera it came from, and marking the
            # reading as "its own", keeps the two numbers from reading as a
            # contradiction.
            camera = _camera_label(q.last_seen_source)
            if q.last_seen_conf is not None:
                return (
                    f"{base} {camera} currently has {q.last_seen_holder} in view "
                    f"(its own detector confidence: {q.last_seen_conf:.0%})."
                )
            return f"{base} {camera} currently has {q.last_seen_holder} in view."
        return f"{base} Last directly seen with {q.last_seen_holder} {gap:.1f}s ago; nothing since suggests a handoff."
    if q.last_seen_holder:
        return (
            f"{base} Last directly seen with {q.last_seen_holder}, but {q.top_holder} is now "
            f"the most reachable candidate."
        )
    return base


def _what(q: BeliefQuery, facts: list[str]) -> str:
    if not facts:
        return "No recent evidence to report yet."
    lines = "\n".join(f"- {f}" for f in facts)
    return (
        f"Recent evidence:\n{lines}\n"
        f"Current best guess: {q.top_holder} ({q.top_prob:.0%} confidence)."
    )


def _how_confident(q: BeliefQuery) -> str:
    certainty = "fairly certain" if q.entropy < HIGH_ENTROPY_BITS else "quite uncertain"
    return (
        f"Confidence in {q.top_holder}: {q.top_prob:.0%}. "
        f"Distribution entropy is {q.entropy:.2f} bits, so the model is {certainty}."
    )


def answer(question_type: QuestionType, belief_query: BeliefQuery, facts: list[str]) -> str:
    if question_type == "what":
        return _what(belief_query, facts)
    if question_type == "how_confident":
        return _how_confident(belief_query)
    return _who(belief_query)
