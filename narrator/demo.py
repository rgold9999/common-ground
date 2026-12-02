"""Non-interactive demo: play a scenario's detection stream through the
belief model, then ask the narrator the three canonical audience questions.

Uses the LLM backend if ANTHROPIC_API_KEY is set, otherwise the offline
template narrator; either way the demo prints which backend answered.

Usage: python -m narrator.demo [scenario_key] [stop_t]
  scenario_key defaults to "2" (walk_behind); stop_t defaults to the full
  scenario duration, or pass e.g. 10.0 to ask mid-occlusion.
"""

from __future__ import annotations

import sys

from sim.scenarios import get_scenario

from perception.config import PerceptionConfig
from perception.stream import DetectionStream

from belief.model import BeliefModel

from narrator.narrator import Narrator

QUESTIONS = [
    "Who has the ball?",
    "What happened to the ball?",
    "How confident are you?",
]


def main() -> int:
    key = sys.argv[1] if len(sys.argv) > 1 else "2"
    scenario = get_scenario(key)
    stop_t = float(sys.argv[2]) if len(sys.argv) > 2 else scenario.duration_s

    det_stream = DetectionStream(seed=scenario.seed, config=PerceptionConfig())
    belief = BeliefModel()

    n_steps = int(stop_t / PerceptionConfig().tick_interval_s) + 1
    for i in range(n_steps):
        t = min(i * PerceptionConfig().tick_interval_s, stop_t)
        for event in det_stream.tick(t, scenario.snapshot_at(t)):
            belief.observe(event)

    narrator = Narrator()
    q = belief.query()
    print(f"scenario: {scenario.name}  final t={q.t:.1f}s")
    print(f"belief: top={q.top_holder} prob={q.top_prob:.2f} entropy={q.entropy:.2f}")
    print()

    for question in QUESTIONS:
        result = narrator.answer(question, q)
        print(f"Q: {question}")
        print(f"A [{result.backend}]: {result.text}")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
