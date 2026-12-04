"""The three automated 'brains' compared each round (the fourth is the
live audience, collected separately in game/run_game.py):

  - belief_alone: the belief model's own top holder (pure code, M3)
  - llm_alone: the LLM given ONLY the raw detection log, no belief state
  - hybrid: the LLM given the belief state too (this is just M4's narrator)

Confidence/probability numbers always come from the belief model; the LLM
conditions only ever contribute an identity guess (P1/P2/P3/UNKNOWN).
"""

from __future__ import annotations

import os
import re

from belief.model import UNKNOWN, BeliefQuery

from narrator import llm as llm_backend
from narrator.narrator import Narrator

PLAYER_MENTION_RE = re.compile(r"\bP[123]\b", re.IGNORECASE)
UNKNOWN_WORDS_RE = re.compile(r"\b(unknown|nobody|no one|unclear|unsure)\b", re.IGNORECASE)


def extract_player_mention(text: str) -> str | None:
    """Best-effort parse of a free-text LLM answer into a guess. Returns
    None if nothing could be parsed (caller decides the fallback)."""
    m = PLAYER_MENTION_RE.search(text)
    if m:
        return m.group(0).upper()
    if UNKNOWN_WORDS_RE.search(text):
        return UNKNOWN
    return None


def _naive_last_seen_holder(event_log: list[dict]) -> str:
    for e in reversed(event_log):
        if e["type"] == "ball_seen" and e.get("holder"):
            return e["holder"]
    return UNKNOWN


def belief_alone_guess(belief_query: BeliefQuery) -> dict:
    return {
        "guesser": "belief_alone",
        "guess": belief_query.top_holder,
        "detail": f"{belief_query.top_prob:.0%} confidence (video analytics only, no LLM)",
        "backend": "code",
    }


def llm_alone_guess(event_log: list[dict], use_llm: bool | None = None) -> dict:
    use_llm = bool(os.environ.get("ANTHROPIC_API_KEY")) if use_llm is None else use_llm
    if use_llm:
        try:
            text = llm_backend.answer_blind("Who has the ball?", event_log)
            guess = extract_player_mention(text) or UNKNOWN
            return {"guesser": "llm_alone", "guess": guess, "detail": text, "backend": "llm"}
        except Exception:
            pass  # fall through to the offline heuristic below

    guess = _naive_last_seen_holder(event_log)
    return {
        "guesser": "llm_alone",
        "guess": guess,
        "detail": "offline fallback: last directly-seen holder in the raw log (no LLM reasoning)",
        "backend": "template",
    }


def hybrid_guess(question: str, belief_query: BeliefQuery, narrator: Narrator) -> dict:
    result = narrator.answer(question, belief_query)
    if result.backend == "llm":
        guess = extract_player_mention(result.text) or belief_query.top_holder
    else:
        guess = belief_query.top_holder
    return {"guesser": "hybrid", "guess": guess, "detail": result.text, "backend": result.backend}
