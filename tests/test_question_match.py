"""The rules that keep a cached answer from being served for a different question.

Accuracy with the real models is measured by evals/cache_accuracy.py. Here the cross-encoder is
replaced by a fixed score, so these tests are about the rules and thresholds alone.
"""

import pytest

from pythia.server import question_match


@pytest.fixture
def verifier(monkeypatch):
    class Fixed:
        score = 0.999

        def predict(self, pairs, **_):
            return [self.score]

    fixed = Fixed()
    monkeypatch.setattr(question_match, "_get_verifier", lambda: fixed)
    return fixed


@pytest.mark.parametrize(
    ("cached", "asked", "why"),
    [
        ("What is new in Python 3.12?", "What is new in Python 3.13?", "3.13"),
        ("Who won the World Cup?", "Who won the 2022 World Cup?", "2022"),
        ("Is ibuprofen safe?", "Is ibuprofen not safe?", "negated"),
        ("Can dogs eat grapes?", "Why can't dogs eat grapes?", "negated"),
        ("How to enable IPv6", "How to disable IPv6", "opposite"),
        ("How to install Node", "How to uninstall Node", "opposite"),
        ("Convert Celsius to Fahrenheit", "Convert Fahrenheit to Celsius", "reversed"),
        ("When did World War I end?", "When did World War II end?", "2"),
    ],
)
def test_rules_overrule_a_confident_verifier(verifier, cached, asked, why):
    verdict = question_match.compare(asked, cached, similarity=0.99)
    assert not verdict.same
    assert why in verdict.reason


@pytest.mark.parametrize(
    ("cached", "asked"),
    [
        ("What is RLHF?", "what is rlhf"),
        ("How many people is 1,200,000?", "how many people is 1200000"),
        ("Why doesn't my DNS resolve?", "why does my DNS not resolve"),
    ],
)
def test_the_same_question_matches(verifier, cached, asked):
    assert question_match.compare(asked, cached, similarity=0.9).same


def test_the_bar_rises_when_one_word_is_all_that_differs(verifier):
    verifier.score = 0.96
    assert question_match.compare("reasons for the fall of Rome", "why did Rome fall", 0.9).same
    assert not question_match.compare(
        "side effects of aspirin", "side effects of heparin", 0.9
    ).same
    verifier.score = 0.6
    assert question_match.compare(
        "python reverse a list", "How do I reverse a list in Python?", 0.9
    )


def test_without_the_verifier_only_near_identical_questions_match(monkeypatch):
    monkeypatch.setattr(question_match, "_get_verifier", lambda: None)
    assert question_match.compare("symptoms of the flu", "flu symptoms list", 0.96).same
    assert not question_match.compare("symptoms of the flu", "flu symptoms list", 0.9).same
