"""Round-by-round tally for the four guessers. With ~10-20 rounds this is a
live demo prop, not a statistically meaningful benchmark -- say so in the UI.
"""

from __future__ import annotations

from dataclasses import dataclass, field

GUESSERS = ["audience", "belief_alone", "llm_alone", "hybrid"]


@dataclass
class Scoreboard:
    correct: dict = field(default_factory=lambda: {g: 0 for g in GUESSERS})
    total: dict = field(default_factory=lambda: {g: 0 for g in GUESSERS})

    def record(self, guesser: str, is_correct: bool) -> None:
        self.total[guesser] = self.total.get(guesser, 0) + 1
        if is_correct:
            self.correct[guesser] = self.correct.get(guesser, 0) + 1

    def accuracy(self, guesser: str) -> float:
        t = self.total.get(guesser, 0)
        return (self.correct.get(guesser, 0) / t) if t else 0.0

    def summary(self) -> list[dict]:
        return [
            {
                "guesser": g,
                "correct": self.correct.get(g, 0),
                "total": self.total.get(g, 0),
                "accuracy": self.accuracy(g),
            }
            for g in GUESSERS
        ]
