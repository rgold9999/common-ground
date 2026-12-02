"""Classify a free-text audience question into one of the three canonical
question types from the brief: who has the ball, what happened, how
confident are you. Pure keyword heuristic, no LLM needed to route this.
"""

from __future__ import annotations

from typing import Literal

QuestionType = Literal["who", "what", "how_confident"]


def classify_question(question: str) -> QuestionType:
    q = question.lower()
    if "confiden" in q or "sure" in q or "certain" in q:
        return "how_confident"
    if "happen" in q or "custody" in q or "chain" in q or "history" in q:
        return "what"
    return "who"
