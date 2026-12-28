"""Decide whether two questions share an answer, so the cache never serves a near miss.

Cosine similarity says two questions are about the same topic. A cache needs to know whether they
have the same answer, and those come apart exactly where it hurts: "What is new in Python 3.12?" and
"What is new in Python 3.13?" embed almost identically. Vector search therefore only shortlists
candidates, and each one has to pass two checks here:

1. Deterministic rules for numbers, negation, opposites and swapped direction ("Celsius to
   Fahrenheit" against "Fahrenheit to Celsius"). They cost nothing and never waver.
2. The language model, asked what the difference is. It knows that "tall" and "height" are the same
   thing and that the Roman Republic and the Roman Empire are not. No similarity score does.

``evals/cache_accuracy.py`` measures the effect of both.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from pythia.server.llm_client import LLMClient

logger = logging.getLogger(__name__)

_JUDGE_SYSTEM = """You decide whether an answer stored for one question can be given to another person who asks a second question.
Say yes only if a complete, correct answer to the first question fully answers the second one, and nothing in it is about something else. A different person, place, product, period, version, quantity, direction or purpose means no. Different wording of the same thing means yes. If one question is broader or narrower than the other, say no.
Return JSON: {"difference": "<what differs in meaning, in at most ten words, or none>", "same": true or false}"""

_NUMBER_WORDS = {
    word: str(value)
    for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve".split()
    )
}
_ROMAN = {"ii": "2", "iii": "3", "iv": "4", "vi": "6", "vii": "7", "viii": "8", "ix": "9"}
_QUESTION_WORDS = frozenset({"what", "how", "why", "who", "when", "where", "which"})
_SCAFFOLDING = frozenset(
    "a an the is are was were do does did i you we my your to in on of for it can could should "
    "explain describe define tell me about please simply thi".split()
)
_NEGATIONS = frozenset({"not", "no", "never", "without", "cannot", "nor", "non"})

# Each pair is two sets of stems. Questions are opposed when one side of a pair appears only in the
# first question and the other side only in the second.
_OPPOSITES = [
    (left.split(), right.split())
    for left, right in (
        ("increas rais gain rise ris rose grow", "decreas lower reduc los fall fell shrink drop"),
        ("best top", "worst"),
        ("advantage pro benefit", "disadvantage con drawback downside"),
        ("before", "after"),
        ("open start begin", "clos stop end finish"),
        ("largest biggest most highest maximum max longest", "smallest least lowest minimum min"),
        ("fastest quickest", "slowest"),
        ("cheapest", "expensive"),
        ("hot warm", "cold cool"),
        ("buy", "sell"),
        ("import", "export"),
        ("upload", "download"),
        ("encrypt", "decrypt"),
        ("encod", "decod"),
        ("enabl", "disabl"),
        ("allow permit", "forbid ban block prohibit"),
        ("cause", "consequence effect result"),
        ("symptom", "treatment cure"),
        ("upgrade", "downgrade"),
        ("add creat", "remov delet"),
        ("water", "fat"),
        ("oldest", "newest youngest"),
        ("lock", "unlock"),
        ("legal", "illegal"),
        ("safe", "unsafe dangerous"),
    )
]
_NEGATING_PREFIXES = ("un", "dis", "non", "in", "de")
# In a lookahead, so that "from paris to london" yields "paris to london" as well
_DIRECTION = re.compile(r"(?=\b(\w+) (?:to|into|from|than|before|after) (\w+))")


@dataclass(frozen=True)
class Verdict:
    """Whether a cached question can answer a new one, and in plain words why not."""

    same: bool
    reason: str = ""


def _normalize(question: str) -> str:
    text = question.lower().replace("’", "'")
    text = re.sub(r"\b(can)'t\b", "can not", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.+#/%$-]", " ", text)).strip(" .")


def _numbers(text: str) -> frozenset[str]:
    found = set(re.findall(r"\d+(?:\.\d+)*", text))
    found.update(_NUMBER_WORDS[w] for w in text.split() if w in _NUMBER_WORDS)
    found.update(_ROMAN[w] for w in text.split() if w in _ROMAN)
    # "one" is usually a pronoun ("which one is faster"), so it never decides on its own.
    return frozenset(found - {"1"}) | (
        frozenset({"1"}) if re.search(r"\b1\b", text) else frozenset()
    )


def _has_stem(words: set[str], stems: list[str]) -> bool:
    return any(w == s or (len(s) > 3 and w.startswith(s)) for w in words for s in stems)


def _rule_conflict(a: str, b: str) -> str:
    """Return why ``a`` and ``b`` (both normalized) cannot share an answer, or an empty string."""
    numbers_a, numbers_b = _numbers(a), _numbers(b)
    if numbers_a != numbers_b:
        only_a, only_b = sorted(numbers_a - numbers_b), sorted(numbers_b - numbers_a)
        if only_a and only_b:
            return f"it asks about {', '.join(only_a)}, not {', '.join(only_b)}"
        return f"only one of them mentions {', '.join(only_a or only_b)}"

    words_a, words_b = set(a.split()), set(b.split())
    if bool(words_a & _NEGATIONS) != bool(words_b & _NEGATIONS):
        return "one of them is negated"

    only_a, only_b = words_a - words_b, words_b - words_a
    for left, right in _OPPOSITES:
        if (_has_stem(only_a, left) and _has_stem(only_b, right)) or (
            _has_stem(only_a, right) and _has_stem(only_b, left)
        ):
            return "they ask for opposite things"
    for one, other in ((only_a, only_b), (only_b, only_a)):
        if any(prefix + word in other for word in one for prefix in _NEGATING_PREFIXES):
            return "they ask for opposite things"

    pairs_a, pairs_b = set(_DIRECTION.findall(a)), set(_DIRECTION.findall(b))
    if any((y, x) in pairs_b and (y, x) not in pairs_a for x, y in pairs_a):
        return "the direction is reversed"
    return ""


def _content(text: str) -> tuple[list[str], set[str]]:
    """Split a normalized question into its content words, in order, and its question words."""
    words = text.split()
    singular = [w[:-1] if len(w) > 3 and w[-1] == "s" and w[-2] != "s" else w for w in words]
    asked = _QUESTION_WORDS.intersection(words)
    return [w for w in singular if w not in _SCAFFOLDING and w not in _QUESTION_WORDS], asked


def same_wording(a: str, b: str) -> bool:
    """Whether two normalized questions use the same words, give or take filler and a moved one."""
    (words_a, asked_a), (words_b, asked_b) = _content(a), _content(b)
    # "python reverse a list" moves one word to the front. "Did A buy B?" against "Did B buy A?"
    # cannot be explained that way.
    moved = (words_a, words_a[1:] + words_a[:1], words_a[-1:] + words_a[:-1])
    return bool(words_a) and words_b in moved and not (asked_a and asked_b and asked_a != asked_b)


async def compare(question: str, stored: str, llm: LLMClient | None) -> Verdict:
    """Decide whether the answer to ``stored`` also answers ``question``.

    Without a model, only the same wording counts as the same question.
    """
    a, b = _normalize(stored), _normalize(question)
    if a == b:
        return Verdict(True)
    if conflict := _rule_conflict(a, b):
        return Verdict(False, conflict)
    if same_wording(a, b):
        return Verdict(True)
    if llm is None:
        return Verdict(False, "it is worded differently")
    try:
        reply = json.loads(
            await llm.generate(
                _JUDGE_SYSTEM,
                f"First question: {stored}\nSecond question: {question}",
                json_mode=True,
            )
        )
        if reply["same"] is True:
            return Verdict(True)
        return Verdict(False, str(reply.get("difference") or "").strip(" .") or _UNSURE)
    except Exception as exc:
        logger.warning("Could not compare questions: %s", exc)
        return Verdict(False, _UNSURE)


_UNSURE = "it may ask something else"
