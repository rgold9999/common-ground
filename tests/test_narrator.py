from belief.model import BeliefQuery

from narrator import llm, template
from narrator.custody import summarize_evidence
from narrator.narrator import Narrator
from narrator.questions import classify_question


def _query(**overrides) -> BeliefQuery:
    defaults = dict(
        t=10.0,
        top_holder="P2",
        top_prob=0.84,
        distribution={"P1": 0.05, "P2": 0.84, "P3": 0.03, "UNKNOWN": 0.08},
        entropy=0.7,
        last_seen_t=9.6,
        last_seen_holder="P2",
        last_seen_pos=(480.0, 350.0),
        evidence=[
            {"t": 9.4, "source": "cam0", "type": "ball_seen", "holder": "P1", "pos": [400.0, 350.0], "conf": 0.9},
            {"t": 9.6, "source": "cam0", "type": "ball_lost", "last_holder": "P1"},
        ],
    )
    defaults.update(overrides)
    return BeliefQuery(**defaults)


def test_classify_question_variants():
    assert classify_question("Who has the ball?") == "who"
    assert classify_question("What happened to the ball?") == "what"
    assert classify_question("How confident are you?") == "how_confident"
    assert classify_question("Are you sure about that?") == "how_confident"
    assert classify_question("walk me through the chain of custody") == "what"


def test_summarize_evidence_formats_each_event_type():
    events = [
        {"t": 1.0, "type": "ball_seen", "holder": "P1", "pos": [10.0, 20.0], "conf": 0.91},
        {"t": 2.0, "type": "ball_seen", "holder": None, "pos": [15.0, 25.0]},
        {"t": 3.0, "type": "ball_lost", "last_holder": "P1"},
        {"t": 4.0, "type": "person_pos", "id": "P2", "pos": [30.0, 40.0]},
        {"t": 5.0, "type": "person_left_view", "id": "P3"},
    ]
    facts = summarize_evidence(events)
    assert len(facts) == 5
    assert "P1" in facts[0] and "0.91" in facts[0]
    assert "flight" in facts[1]
    assert "lost" in facts[2] and "P1" in facts[2]
    assert "P2" in facts[3]
    assert "P3" in facts[4] and "left" in facts[4]


def test_template_who_contains_exact_belief_numbers():
    q = _query()
    text = template.answer("who", q, summarize_evidence(q.evidence))
    assert "P2" in text
    assert "84%" in text


def test_template_how_confident_contains_entropy_and_prob():
    q = _query()
    text = template.answer("how_confident", q, summarize_evidence(q.evidence))
    assert "84%" in text
    assert "0.70" in text


def test_template_what_lists_facts_and_current_guess():
    q = _query()
    text = template.answer("what", q, summarize_evidence(q.evidence))
    assert "P1" in text  # from the evidence facts
    assert "P2" in text  # current best guess


def test_narrator_falls_back_to_template_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    narrator = Narrator()
    result = narrator.answer("Who has the ball?", _query())
    assert result.backend == "template"
    assert "P2" in result.text


def test_narrator_falls_back_to_template_when_llm_raises(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-test")

    def _boom(*args, **kwargs):
        raise llm.LLMUnavailable("simulated failure, no network call made")

    monkeypatch.setattr(llm, "answer", _boom)
    narrator = Narrator()
    result = narrator.answer("How confident are you?", _query())
    assert result.backend == "template"
    assert "84%" in result.text


def test_narrator_uses_llm_backend_when_available_and_working(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-test")

    def _canned(*args, **kwargs):
        return "canned llm response, no network call made"

    monkeypatch.setattr(llm, "answer", _canned)
    narrator = Narrator()
    result = narrator.answer("Who has the ball?", _query())
    assert result.backend == "llm"
    assert result.text == "canned llm response, no network call made"


def test_narrator_can_be_forced_to_template_explicitly():
    narrator = Narrator(use_llm=False)
    result = narrator.answer("Who has the ball?", _query())
    assert result.backend == "template"
