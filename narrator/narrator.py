"""Narrator orchestrator: tries the LLM backend, falls back to the offline
template narrator on any failure (missing key, network error, bad response)
so the demo never dies.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from belief.model import BeliefQuery

from narrator import llm, template
from narrator.config import NarratorConfig
from narrator.custody import summarize_evidence
from narrator.questions import QuestionType, classify_question


@dataclass(frozen=True)
class NarratorAnswer:
    question: str
    question_type: QuestionType
    backend: str  # "llm" or "template"
    text: str


class Narrator:
    def __init__(self, config: NarratorConfig | None = None, use_llm: bool | None = None):
        self.config = config or NarratorConfig()
        self.use_llm = bool(os.environ.get("ANTHROPIC_API_KEY")) if use_llm is None else use_llm

    def answer(self, question: str, belief_query: BeliefQuery) -> NarratorAnswer:
        question_type = classify_question(question)
        facts = summarize_evidence(belief_query.evidence)

        if self.use_llm:
            try:
                text = llm.answer(question, question_type, belief_query, facts, self.config)
                return NarratorAnswer(question, question_type, "llm", text)
            except Exception:
                pass  # any failure here: fall back to the template narrator below

        text = template.answer(question_type, belief_query, facts)
        return NarratorAnswer(question, question_type, "template", text)
