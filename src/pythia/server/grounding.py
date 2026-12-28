"""Answer grounding: does the source a sentence cites actually contain what the sentence says?

No LLM call, so it runs on every answer. A cited sentence counts as supported when one passage of a
cited source shares enough of its words and uses its figures next to the same words. That catches
invented figures and misplaced citations. It does not judge meaning: a sentence that reuses a
source's words to say the opposite still passes.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

_STOP_WORDS = frozenset(
    "the a an is are was were in on at to for of and or but not with by from as it its this that "
    "be has have had do does can will also which such these those their they than then".split()
)
SUPPORTED_OVERLAP = 0.35
_MIN_CLAIM_CHARS = 10

_QUOTE_CHARS = 280
# The sentence has to be backed by one passage this long, not by words from all over the page.
_PASSAGE_CHARS = 600
# How many words around a figure count as its context, and how many must be the same
_CLAIM_REACH, _SOURCE_REACH, _SHARED_CONTEXT = 6, 12, 2

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# A sentence ends at .!? plus whitespace; citations placed after the full stop belong to it.
_SENTENCE = re.compile(r".+?(?:[.!?](?:\s*\[\d+(?:\s*,\s*\d+)*\])*(?=\s|$)|$)")


@dataclass
class GroundedClaim:
    """A cited sentence, where it sits in the answer, and whether its sources back it up."""

    text: str
    cited_sources: list[int]
    start: int = 0
    end: int = 0
    grounded: bool = False
    # Figures the sources do not contain, and figures they use for something else
    missing_numbers: list[str] = field(default_factory=list)
    misplaced_numbers: list[str] = field(default_factory=list)
    # Per cited source, the passage closest to the claim
    quotes: dict[int, str] = field(default_factory=dict)


@dataclass
class GroundingResult:
    """Overall grounding assessment for an answer."""

    score: float = 0.0  # 0.0 to 1.0
    total_claims: int = 0
    grounded_claims: int = 0
    claims: list[GroundedClaim] = field(default_factory=list)
    label: str = "unverified"
    text: str = ""

    def to_event(self) -> dict:
        """For the web. Offsets count UTF-16 units, as JavaScript strings do."""

        def utf16(position: int) -> int:
            return position + sum(ord(c) > 0xFFFF for c in self.text[:position])

        return {
            "score": self.score,
            "label": self.label,
            "total_claims": self.total_claims,
            "grounded_claims": self.grounded_claims,
            "claims": [
                {
                    "start": utf16(c.start),
                    "end": utf16(c.end),
                    "sources": c.cited_sources,
                    "supported": c.grounded,
                    "missing_numbers": c.missing_numbers,
                    "misplaced_numbers": c.misplaced_numbers,
                    "quotes": c.quotes,
                }
                for c in self.claims
            ],
        }


def cited_indices(text: str) -> list[int]:
    """Every source index cited in ``text``, in order of first appearance."""
    found = [int(n) for group in _CITATION.findall(text) for n in group.split(",")]
    return list(dict.fromkeys(found))


def extract_claims(answer: str) -> list[GroundedClaim]:
    """Extract citation-bearing sentences, line by line so list items stay separate."""
    claims = []
    offset = 0
    for line in answer.splitlines(keepends=True):
        for match in _SENTENCE.finditer(line.rstrip("\n")):
            sentence = match.group()
            cited = cited_indices(sentence)
            clean = re.sub(r"^[\s*#>|-]+|[*_`]", "", _CITATION.sub("", sentence)).strip()
            if cited and len(clean) > _MIN_CLAIM_CHARS:
                claims.append(
                    GroundedClaim(
                        text=clean,
                        cited_sources=cited,
                        start=offset + match.end() - len(sentence.lstrip()),
                        end=offset + match.end(),
                    )
                )
        offset += len(line)
    return claims


def _stem(word: str) -> str:
    """Fold the forms of a word together: accumulate, accumulates, accumulated, accumulating."""
    if word.endswith("ies") and len(word) > 5:
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s", "e"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[: -len(suffix)]
            break
    return word.removesuffix("e") if len(word) > 4 else word


def _words(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[^\W\d_]{2,}", text.lower()) if w not in _STOP_WORDS}


_NUMBER_WORDS = {
    word: str(value)
    for value, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve".split(), start=1
    )
}
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_TOKEN = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+|[%$€£]")
_SCALES = {"thousand", "million", "billion", "trillion", "%", "percent", "$", "€", "£"}
_TIMES = {"second", "minute", "hour", "day", "week", "month", "year"}


def _plain(number: str) -> str:
    """Numbers as they compare across sources: 3.50 is 3.5 and 007 is 7."""
    return number.rstrip("0").rstrip(".") if "." in number else number.lstrip("0") or "0"


def _rounded(number: str) -> str:
    return str(round(float(number)))


def numbers_in(text: str, *, spelled_out: bool = False) -> set[str]:
    """The numbers in a text. ``spelled_out`` adds what they may be written as elsewhere: small
    ones in words, so that "two trips" has a 2, and decimals rounded."""
    found = {_plain(n) for n in _NUMBER.findall(_THOUSANDS.sub("", text))}
    if spelled_out:
        found |= {_rounded(n) for n in found if "." in n}
        words = re.findall(r"[a-z]+", text.lower())
        found |= {_NUMBER_WORDS[w] for w in words if w in _NUMBER_WORDS}
    return found


def word_overlap(claim_text: str, source_text: str) -> float:
    """Fraction of the claim's content words that appear in the source."""
    claim_words = _words(claim_text)
    if not claim_words:
        return 0.0
    return len(claim_words & _words(source_text)) / len(claim_words)


@dataclass(frozen=True)
class _Figure:
    value: str
    scale: str
    context: frozenset[str]


def _figures(text: str, reach: int, *, spelled_out: bool) -> list[_Figure]:
    """Every number with its scale, such as % or million, and the words around it."""
    tokens = _TOKEN.findall(_THOUSANDS.sub("", text.lower()))
    figures = []
    for i, token in enumerate(tokens):
        if token[0].isdigit():
            value = _plain(token)
        elif spelled_out and token in _NUMBER_WORDS:
            value = _NUMBER_WORDS[token]
        else:
            continue
        before, after = tokens[max(0, i - reach) : i], tokens[i + 1 : i + 1 + reach]
        beside = [t.removesuffix("s") for t in (*after[:1], *before[-1:])]
        scale = next((t for t in beside if t in _SCALES or t in _TIMES), "")
        context = frozenset(
            _stem(t)
            for t in before + after
            if t.isalpha() and t not in _STOP_WORDS and t not in _NUMBER_WORDS
        )
        figures.append(_Figure(value, scale.replace("percent", "%"), context))
    return figures


def _same_scale(claim: str, source: str) -> bool:
    if not claim or claim == source:
        return True
    # "12" in a table can mean 12 hours, but 3 million is never just "3"
    return claim in _TIMES and not source


def _misplaced(claim_text: str, source_texts: list[str]) -> list[str]:
    """Figures that the sources contain, but never near the words the claim puts them with.

    A page about batteries may well say 12 and 40. That does not make "lasts 40 hours" true.
    """
    known = [
        figure
        for text in source_texts
        for figure in _figures(text, _SOURCE_REACH, spelled_out=True)
    ]
    misplaced = []
    for figure in _figures(claim_text, _CLAIM_REACH, spelled_out=False):
        # A lone 1 is as often "one of" as a quantity
        if figure.value == "1":
            continue
        # That 394324 turns up in the source by chance is unlikely. A 12 needs more to go by.
        distinctive = len(figure.value.replace(".", "")) > 4
        needed = min(1 if distinctive else _SHARED_CONTEXT, len(figure.context))
        if not any(
            figure.value in (other.value, _rounded(other.value))
            and _same_scale(figure.scale, other.scale)
            and len(figure.context & other.context) >= needed
            for other in known
        ):
            misplaced.append(figure.value)
    return misplaced


def _passages(text: str, max_chars: int) -> list[str]:
    """Runs of sentences up to ``max_chars``, one starting at each sentence."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    passages = []
    for start, sentence in enumerate(sentences):
        passage = sentence
        for following in sentences[start + 1 :]:
            if len(passage) + len(following) >= max_chars:
                break
            passage += " " + following
        passages.append(passage)
    return passages


def closest_passage(claim_text: str, text: str, max_chars: int) -> str:
    """The passage of ``text`` that a reader should look at to check the claim."""
    passages = _passages(text, max_chars)
    figures = numbers_in(claim_text)
    wanted = _words(claim_text) | figures
    shared = [wanted & (_words(p) | numbers_in(p, spelled_out=True)) for p in passages]
    if not any(shared):
        return ""
    # A word that is all over the page says little about which passage is meant. A figure says a lot.
    common = Counter(word for words in shared for word in words)
    scores = [sum((3 if w in figures else 1) / common[w] ** 0.5 for w in ws) for ws in shared]
    # Of the passages that say it, take the one that starts closest to it
    best = max(range(len(passages)), key=lambda i: (round(scores[i], 6), i))
    # Text taken from HTML has footnote markers and a space where a tag was: "Greece . [ 2 ] She"
    quote = re.sub(r"\s*\[\s*(?:\d+|[a-z]|edit)\s*\]", "", passages[best])
    quote = re.sub(r"\s+([.,;:!?)])", r"\1", quote).rstrip("[( ")
    return quote if len(quote) <= max_chars else quote[:max_chars].rsplit(" ", 1)[0] + " …"


def verify_grounding(
    answer: str, sources: list[dict], evidence: dict[int, str] | None = None
) -> GroundingResult:
    """Check each cited sentence against the text of the sources it cites.

    ``evidence`` maps a source index to the full text the model was given for it (a scraped page).
    Sources without an entry are judged by their title and search snippet.

    One passage has to contain enough of the sentence's words, and its figures have to stand near
    the same words as in the source. ``evals/grounding_accuracy.py`` measures how well that works.
    """
    claims = extract_claims(answer)
    if not claims:
        return GroundingResult(score=0.0, label="no-claims", text=answer)

    evidence = evidence or {}
    text_of = {
        s.get("index", 0): "\n".join(
            filter(None, (s.get("title"), s.get("snippet"), evidence.get(s.get("index", 0))))
        )
        for s in sources
    }
    passages_of = {index: _passages(text, _PASSAGE_CHARS) for index, text in text_of.items()}

    for claim in claims:
        cited = [index for index in claim.cited_sources if index in text_of]
        texts = [text_of[index] for index in cited]
        known = numbers_in("\n".join(texts), spelled_out=True)
        claim.missing_numbers = sorted(numbers_in(claim.text) - known)
        claim.misplaced_numbers = [
            n for n in _misplaced(claim.text, texts) if n not in claim.missing_numbers
        ]
        overlap = max(
            (word_overlap(claim.text, p) for index in cited for p in passages_of[index]),
            default=0.0,
        )
        claim.grounded = (
            overlap >= SUPPORTED_OVERLAP
            and not claim.missing_numbers
            and not claim.misplaced_numbers
        )
        for index in cited:
            if quote := closest_passage(claim.text, evidence.get(index, ""), _QUOTE_CHARS):
                claim.quotes[index] = quote

    grounded = sum(c.grounded for c in claims)
    score = grounded / len(claims)
    if score >= 0.8:
        label = "well-grounded"
    elif score >= 0.5:
        label = "partially-grounded"
    else:
        label = "weakly-grounded"
    return GroundingResult(
        score=round(score, 2),
        total_claims=len(claims),
        grounded_claims=grounded,
        claims=claims,
        label=label,
        text=answer,
    )
