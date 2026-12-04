"""The two automated 'brains' compared each round (the other two are the
live audience and the LLM-only guesser, dropped -- see STATUS.md -- from
game/run_game.py):

  - belief_alone: the belief model's own top holder (pure code, M3)
  - hybrid: the LLM given the belief state too (this is just M4's narrator)

Confidence/probability numbers always come from the belief model; the
hybrid condition only ever contributes an identity guess (P1/P2/P3/UNKNOWN).
"""

from __future__ import annotations

import re

from belief.model import UNKNOWN, BeliefQuery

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


def belief_alone_guess(belief_query: BeliefQuery) -> dict:
    return {
        "guesser": "belief_alone",
        "guess": belief_query.top_holder,
        "detail": f"{belief_query.top_prob:.0%} confidence (video analytics only, no LLM)",
        "backend": "code",
    }


def hybrid_guess(question: str, belief_query: BeliefQuery, narrator: Narrator) -> dict:
    result = narrator.answer(question, belief_query)
    if result.backend == "llm":
        guess = extract_player_mention(result.text) or belief_query.top_holder
    else:
        guess = belief_query.top_holder
    return {"guesser": "hybrid", "guess": guess, "detail": result.text, "backend": result.backend}
