"""What keeps a stored answer from being given to a different question.

How well a real model judges is measured by evals/cache_accuracy.py.
"""

import json

import pytest

from pythia.server.question_match import compare


class Judge:
    def __init__(self, reply=None):
        self.reply = reply
        self.asked = 0

    async def generate(self, system, user, json_mode=False, model=None):
        self.asked += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


YES = json.dumps({"difference": "none", "same": True})


@pytest.mark.parametrize(
    ("stored", "asked", "why"),
    [
        ("What is new in Python 3.12?", "What is new in Python 3.13?", "3.13"),
        ("Who won the World Cup?", "Who won the 2022 World Cup?", "2022"),
        ("Is ibuprofen safe?", "Is ibuprofen not safe?", "negated"),
        ("Can dogs eat grapes?", "Why can't dogs eat grapes?", "negated"),
        ("How to enable IPv6", "How to disable IPv6", "opposite"),
        ("How to install Node", "How to uninstall Node", "opposite"),
        ("Convert Celsius to Fahrenheit", "Convert Fahrenheit to Celsius", "reversed"),
        ("train from paris to london", "train from london to paris", "reversed"),
        ("When did World War I end?", "When did World War II end?", "2"),
    ],
)
async def test_rules_decide_before_the_model_is_asked(stored, asked, why):
    judge = Judge(YES)
    verdict = await compare(asked, stored, judge)
    assert not verdict.same
    assert why in verdict.reason
    assert judge.asked == 0


@pytest.mark.parametrize(
    ("stored", "asked"),
    [
        ("What is RLHF?", "what is rlhf"),
        ("How many people is 1,200,000?", "how many people is 1200000"),
        ("python reverse a list", "How do I reverse a list in Python?"),
    ],
)
async def test_the_same_words_need_no_model(stored, asked):
    assert (await compare(asked, stored, None)).same


async def test_the_model_decides_on_other_words_and_its_reason_is_kept():
    question = "Why did the Roman Empire fall?", "Why did the Roman Republic fall?"
    no = Judge(json.dumps({"difference": "Republic versus Empire", "same": False}))
    verdict = await compare(*question, no)
    assert (verdict.same, verdict.reason) == (False, "Republic versus Empire")
    assert (
        await compare("Explain photosynthesis", "How does photosynthesis work?", Judge(YES))
    ).same


@pytest.mark.parametrize("reply", [RuntimeError("down"), "not json", "{}", '{"same": "true"}'])
async def test_doubt_is_never_a_match(reply):
    verdict = await compare("symptoms of influenza", "signs of the flu", Judge(reply))
    assert not verdict.same
    assert verdict.reason
