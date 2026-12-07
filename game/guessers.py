"""The automated guesser compared against the live audience each round
(a second one, belief_alone/"video analytics", and before that a third,
an LLM-only guesser, were both dropped -- see STATUS.md):

  - hybrid: the embodied AI -- CONCORD's certified belief state (3 camera
    agents fused into one), handed to the LLM narrator (M4) to answer in
    its own words. The guess itself still always traces back to the
    belief state's own top holder; the LLM only ever contributes an
    identity guess (P1/P2/P3/UNKNOWN) when it can't be parsed from its text.

Confidence/probability numbers always come from the belief model, never
the LLM.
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


def hybrid_guess(question: str, belief_query: BeliefQuery, narrator: Narrator) -> dict:
    result = narrator.answer(question, belief_query)
    if result.backend == "llm":
        guess = extract_player_mention(result.text) or belief_query.top_holder
    else:
        guess = belief_query.top_holder
    return {"guesser": "hybrid", "guess": guess, "detail": result.text, "backend": result.backend}
