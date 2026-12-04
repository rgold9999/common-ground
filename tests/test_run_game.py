"""Regression tests for the fairness rule: the ball must never be visible
to whoever is guessing except at the moment it's genuinely detected during
live play, or at the reveal (where showing ground truth is the point).
"""

from game.run_game import PLAYING, QUESTION, REVEAL, THINKING, should_show_ball


def test_ball_shown_while_playing_only_if_detected():
    assert should_show_ball(PLAYING, ball_detected=True) is True
    assert should_show_ball(PLAYING, ball_detected=False) is False


def test_ball_always_hidden_during_question_and_thinking():
    # this is the actual bug the user caught: even if the ball happened to
    # be detected the instant play paused, the question must still hide it
    assert should_show_ball(QUESTION, ball_detected=True) is False
    assert should_show_ball(QUESTION, ball_detected=False) is False
    assert should_show_ball(THINKING, ball_detected=True) is False
    assert should_show_ball(THINKING, ball_detected=False) is False


def test_ball_always_shown_at_reveal():
    assert should_show_ball(REVEAL, ball_detected=True) is True
    assert should_show_ball(REVEAL, ball_detected=False) is True
