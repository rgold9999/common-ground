"""Offline narrator: plain string templates, no network, no LLM.

Used whenever no ANTHROPIC_API_KEY is set, or the LLM call fails for any
reason, so the demo never dies on a network or policy issue. Every number
here is read straight from the belief model's output, never recomputed.
"""

from __future__ import annotations

from belief.model import UNKNOWN, BeliefQuery

from narrator.questions import QuestionType

HIGH_ENTROPY_BITS = 1.0  # ~ equivalent to real uncertainty among 2+ states


def _who(q: BeliefQuery) -> str:
    if q.top_holder == UNKNOWN:
        return (
            f"Unknown right now. Nobody is confidently holding the ball "
            f"(best guess is {q.top_holder} at only {q.top_prob:.0%})."
        )
    return f"{q.top_holder} most likely has the ball, at {q.top_prob:.0%} confidence."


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
