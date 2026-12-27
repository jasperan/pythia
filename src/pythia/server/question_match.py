"""Decide whether two questions share an answer, so the cache never serves a near miss.

Cosine similarity says two questions are about the same topic. A cache needs to know whether they
have the same answer, and those come apart exactly where it hurts: "What is new in Python 3.12?" and
"What is new in Python 3.13?" embed almost identically. Vector search therefore only shortlists
candidates, and each one has to pass two checks here:

1. Deterministic rules for what embeddings are known to blur: numbers, negation, opposites and
   swapped direction ("Celsius to Fahrenheit" against "Fahrenheit to Celsius").
2. A small cross-encoder that reads both questions together and was trained to spot duplicates.

``evals/cache_accuracy.py`` measures the effect of both.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass

from pythia.embeddings import quiet_loading

logger = logging.getLogger(__name__)

VERIFIER_MODEL = "cross-encoder/quora-distilroberta-base"
# Calibrated on 40k labelled Quora pairs. Among shortlisted pairs, those scoring 0.5 to 0.8 share an
# answer only two times in three; above 0.95 it is nine in ten or better. A miss costs a few seconds
# and a wrong answer costs trust, so the bar is high, and higher still when a single word or the word
# order is all that tells the questions apart. Pure rephrasing only needs the verifier not to object.
_ACCEPT = 0.95
_ACCEPT_ONE_WORD_APART = 0.98
_ACCEPT_SAME_WORDING = 0.5
# Without the cross-encoder (first run offline, say) only near-verbatim repeats are trusted.
_UNVERIFIED_SIMILARITY = 0.95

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
_DIRECTION = re.compile(r"(\w+) (?:to|into|from|than|before|after) (\w+)")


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


def _required_score(a: str, b: str) -> float:
    """How sure the verifier has to be, given how two normalized questions differ on the surface."""
    (words_a, asked_a), (words_b, asked_b) = _content(a), _content(b)
    # "python reverse a list" moves one word to the front. "Did A buy B?" against "Did B buy A?"
    # cannot be explained that way.
    moved = (words_a, words_a[1:] + words_a[:1], words_a[-1:] + words_a[:-1])
    if words_a and words_b in moved and not (asked_a and asked_b and asked_a != asked_b):
        return _ACCEPT_SAME_WORDING
    changed = len(set(words_a) - set(words_b)), len(set(words_b) - set(words_a))
    return _ACCEPT_ONE_WORD_APART if changed in ((0, 0), (1, 1)) else _ACCEPT


_verifier = None
_verifier_failed = False
_lock = threading.Lock()


def _get_verifier():
    """Load the cross-encoder once. Returns None, once and for all, when it cannot be loaded."""
    global _verifier, _verifier_failed
    if _verifier is None and not _verifier_failed:
        with _lock:
            if _verifier is None and not _verifier_failed:
                try:
                    from sentence_transformers import CrossEncoder

                    quiet_loading()
                    _verifier = CrossEncoder(VERIFIER_MODEL, device="cpu")
                except Exception as exc:
                    _verifier_failed = True
                    logger.warning(
                        "Cache verifier %s unavailable (%s); only near-identical questions will "
                        "be answered from memory",
                        VERIFIER_MODEL,
                        exc,
                    )
    return _verifier


def warm_up() -> None:
    """Load the verifier ahead of the first question."""
    _get_verifier()


def compare(question: str, cached_question: str, similarity: float) -> Verdict:
    """Decide whether the answer stored for ``cached_question`` also answers ``question``."""
    a, b = _normalize(question), _normalize(cached_question)
    if a == b:
        return Verdict(True)
    if reason := _rule_conflict(b, a):
        return Verdict(False, reason)
    verifier = _get_verifier()
    if verifier is None:
        if similarity >= _UNVERIFIED_SIMILARITY:
            return Verdict(True)
        return Verdict(False, "it is similar, but could not be verified")
    score = float(verifier.predict([(question, cached_question)], show_progress_bar=False)[0])
    if score >= _required_score(a, b):
        return Verdict(True)
    return Verdict(False, "it asks something different")
