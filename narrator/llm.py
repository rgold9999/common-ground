"""LLM narrator backend (Anthropic API). Text only: no video or images are
ever sent, only the belief model's output and a list of plain-text evidence
facts.

The LLM explains these numbers; it must never invent, adjust, or
recompute them. It also never sees ground truth, only what perception
detected and what the belief model computed from that.
"""

from __future__ import annotations

import json
import os

from belief.model import BeliefQuery

from narrator.config import NarratorConfig
from narrator.questions import QuestionType

SYSTEM_PROMPT = """You are the narrator for a live demo of "World State": a physical \
memory layer that tracks a ball being passed between three players (P1, P2, P3) in a \
room, using a camera and a belief model.

A separate belief model (pure code, not you) has already computed a probability \
distribution over who holds the ball, its entropy, and a short list of recent \
evidence events. These numbers are given to you below and are FINAL: you must never \
invent, adjust, recompute, or second-guess any probability, confidence, or entropy \
value. Only restate the numbers you are given, in your own words.

You do not have access to ground truth. You only know what the camera detected and \
what the belief model computed from it. If the evidence is thin or the distribution \
is spread out, say so honestly rather than sounding more certain than the numbers \
support.

Answer the audience's question in 1-3 short sentences, in a lively but precise tone \
suitable for a live demo."""

BLIND_SYSTEM_PROMPT = """You are one of three independent guessers in a hackathon demo \
that tracks a ball passed between three players (P1, P2, P3) in a room. You are given \
ONLY the raw camera detection log below: no computed probabilities, no belief state, no \
ground truth. Infer, from this raw evidence alone, who most likely holds the ball right \
now. State your single best guess (P1, P2, P3, or Unknown) clearly near the start of \
your answer, then briefly explain your reasoning in 1-2 more sentences. Be honest if \
the evidence is genuinely ambiguous -- guessing Unknown is a valid, scored answer."""


class LLMUnavailable(Exception):
    """Raised whenever the LLM backend can't be used; callers should fall
    back to the template narrator."""


def _client():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise LLMUnavailable("no ANTHROPIC_API_KEY set")
    try:
        import anthropic
    except ImportError as exc:
        raise LLMUnavailable("anthropic package not installed") from exc
    return anthropic.Anthropic(api_key=api_key)


def _build_user_message(
    question: str, question_type: QuestionType, belief_query: BeliefQuery, facts: list[str]
) -> str:
    dist_str = ", ".join(f"{k}={v:.3f}" for k, v in belief_query.distribution.items())
    facts_str = "\n".join(f"- {f}" for f in facts) or "(no recent evidence)"
    return f"""Audience question: "{question}" (type: {question_type})

Belief model output (computed in code, final, do not change these numbers):
- top holder: {belief_query.top_holder}
- top probability: {belief_query.top_prob:.3f}
- full distribution: {dist_str}
- entropy: {belief_query.entropy:.3f} bits
- last direct sighting: t={belief_query.last_seen_t}, holder={belief_query.last_seen_holder}, \
pos={belief_query.last_seen_pos}

Recent evidence events (chronological, oldest first):
{facts_str}

Answer the audience's question now."""


def answer(
    question: str,
    question_type: QuestionType,
    belief_query: BeliefQuery,
    facts: list[str],
    config: NarratorConfig | None = None,
) -> str:
    config = config or NarratorConfig()
    client = _client()
    user_content = _build_user_message(question, question_type, belief_query, facts)

    try:
        response = client.messages.create(
            model=config.model,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        )
    except Exception as exc:  # noqa: BLE001 - any failure here means "fall back"
        raise LLMUnavailable(str(exc)) from exc

    text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    ).strip()
    if not text:
        raise LLMUnavailable("empty response from model")
    return text


def answer_blind(
    question: str, event_log: list[dict], config: NarratorConfig | None = None
) -> str:
    """The 'LLM alone' condition: no belief state, no ground truth, just the
    raw detection log. Used to compare against the belief model and the
    hybrid (belief + LLM) condition in the game layer's scoreboard.
    """
    config = config or NarratorConfig()
    client = _client()
    events_str = "\n".join(json.dumps(e) for e in event_log) or "(no events)"
    user_content = f"""Audience question: "{question}"

Raw camera detection events (chronological, oldest first):
{events_str}

Answer the question now, from this raw evidence alone."""

    try:
        response = client.messages.create(
            model=config.model,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            system=BLIND_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        )
    except Exception as exc:
        raise LLMUnavailable(str(exc)) from exc

    text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    ).strip()
    if not text:
        raise LLMUnavailable("empty response from model")
    return text
