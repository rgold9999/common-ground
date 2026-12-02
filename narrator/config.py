from dataclasses import dataclass


@dataclass(frozen=True)
class NarratorConfig:
    # Fast/cheap model is enough for a one-to-three-sentence live-demo answer.
    # Adjust if your ANTHROPIC_API_KEY account has a different model available.
    model: str = "claude-haiku-5-5"
    max_tokens: int = 200
    temperature: float = 0.4
