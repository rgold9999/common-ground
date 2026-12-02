from belief.model import UNKNOWN, BeliefQuery

from narrator import llm
from narrator.narrator import Narrator

from game.guessers import (
    belief_alone_guess,
    extract_player_mention,
    hybrid_guess,
    llm_alone_guess,
)


def _query(top_holder="P1", top_prob=0.9):
    return BeliefQuery(
        t=5.0,
        top_holder=top_holder,
        top_prob=top_prob,
        distribution={"P1": 0.9, "P2": 0.05, "P3": 0.03, "UNKNOWN": 0.02},
        entropy=0.4,
        last_seen_t=4.8,
        last_seen_holder=top_holder,
        last_seen_pos=(100.0, 100.0),
        evidence=[],
    )


def test_extract_player_mention_finds_player_id():
    assert extract_player_mention("I think P2 has it.") == "P2"
    assert extract_player_mention("p3 is holding the ball") == "P3"


def test_extract_player_mention_finds_unknown_words():
    assert extract_player_mention("It's genuinely unclear who has it.") == UNKNOWN
    assert extract_player_mention("Nobody seems to have it right now.") == UNKNOWN


def test_extract_player_mention_returns_none_when_unparseable():
    assert extract_player_mention("That's a great question about the room.") is None


def test_belief_alone_guess_matches_belief_query():
    q = _query(top_holder="P2", top_prob=0.77)
    g = belief_alone_guess(q)
    assert g["guesser"] == "belief_alone"
    assert g["guess"] == "P2"
    assert g["backend"] == "code"


def test_llm_alone_guess_offline_fallback_uses_last_seen_holder(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    event_log = [
        {"t": 1.0, "type": "ball_seen", "holder": "P1", "pos": [1, 1], "conf": 0.9},
        {"t": 2.0, "type": "ball_lost", "last_holder": "P1"},
        {"t": 3.0, "type": "ball_seen", "holder": "P3", "pos": [2, 2], "conf": 0.9},
    ]
    g = llm_alone_guess(event_log)
    assert g["backend"] == "template"
    assert g["guess"] == "P3"


def test_llm_alone_guess_offline_fallback_unknown_with_no_ball_seen(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    event_log = [{"t": 1.0, "type": "person_pos", "id": "P1", "pos": [1, 1]}]
    g = llm_alone_guess(event_log)
    assert g["guess"] == UNKNOWN


def test_llm_alone_guess_uses_llm_backend_when_available(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-test")

    def _canned(*args, **kwargs):
        return "My best guess is P2, based on the last sighting."

    monkeypatch.setattr(llm, "answer_blind", _canned)
    g = llm_alone_guess([{"t": 0.0, "type": "ball_seen", "holder": "P1", "pos": [0, 0], "conf": 0.9}])
    assert g["backend"] == "llm"
    assert g["guess"] == "P2"


def test_hybrid_guess_falls_back_to_belief_top_when_template():
    narrator = Narrator(use_llm=False)
    q = _query(top_holder="P3", top_prob=0.6)
    g = hybrid_guess("Who has the ball?", q, narrator)
    assert g["backend"] == "template"
    assert g["guess"] == "P3"


def test_hybrid_guess_parses_llm_mention_even_if_different_from_belief_top(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-test")

    def _canned(*args, **kwargs):
        return "Based on the evidence, P2 looks most likely to have it now."

    monkeypatch.setattr(llm, "answer", _canned)
    narrator = Narrator()
    q = _query(top_holder="P1", top_prob=0.55)  # belief says P1, LLM text says P2
    g = hybrid_guess("Who has the ball?", q, narrator)
    assert g["backend"] == "llm"
    assert g["guess"] == "P2"
