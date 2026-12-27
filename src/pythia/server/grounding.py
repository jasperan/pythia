"""Answer grounding: does the source a sentence cites actually contain what the sentence says?

No LLM call, so it runs on every answer. A cited sentence counts as supported when every number in
it appears in a cited source and enough of its content words do too. This catches invented figures
and misplaced citations. It does not judge meaning: a sentence that reuses a source's words to say
the opposite still passes.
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
    missing_numbers: list[str] = field(default_factory=list)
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

    def to_event(self) -> dict:
        return {
            "score": self.score,
            "label": self.label,
            "total_claims": self.total_claims,
            "grounded_claims": self.grounded_claims,
            "claims": [
                {
                    "start": c.start,
                    "end": c.end,
                    "sources": c.cited_sources,
                    "supported": c.grounded,
                    "missing_numbers": c.missing_numbers,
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
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def _words(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[^\W\d_]{2,}", text.lower()) if w not in _STOP_WORDS}


_NUMBER_WORDS = {
    word: str(value)
    for value, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve".split(), start=1
    )
}


def _numbers(text: str) -> set[str]:
    """Numbers as they compare across sources: 1,200 is 1200 and 3.50 is 3.5."""
    joined = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    found = re.findall(r"\d+(?:\.\d+)?", joined)
    return {n.rstrip("0").rstrip(".") if "." in n else n.lstrip("0") or "0" for n in found}


def numbers_in(text: str, *, spelled_out: bool = False) -> set[str]:
    """As ``_numbers``, plus on request those in words: "two trips" backs up a claim of 2."""
    if not spelled_out:
        return _numbers(text)
    spelled = {_NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in _NUMBER_WORDS}
    return _numbers(text) | spelled


def closest_passage(claim_text: str, text: str, max_chars: int) -> str:
    """The sentence of ``text`` sharing most words with the claim, with a little of what follows."""
    wanted = _words(claim_text) | _numbers(claim_text)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    if not sentences:
        return ""

    # A word that is all over the page says little about which sentence is meant.
    shared = [wanted & (_words(s) | _numbers(s)) for s in sentences]
    common = Counter(word for words in shared for word in words)
    scores = [sum(1 / common[word] for word in words if word.isalpha()) for words in shared]
    best = max(range(len(sentences)), key=lambda i: (scores[i], len(shared[i])))
    if not shared[best]:
        return ""
    quote = sentences[best]
    for following in sentences[best + 1 :]:
        if len(quote) + len(following) >= max_chars:
            break
        quote += " " + following
    return quote if len(quote) <= max_chars else quote[:max_chars].rsplit(" ", 1)[0] + " …"


def word_overlap(claim_text: str, source_text: str) -> float:
    """Fraction of the claim's content words that appear in the source."""
    claim_words = _words(claim_text)
    if not claim_words:
        return 0.0
    return len(claim_words & _words(source_text)) / len(claim_words)


def verify_grounding(
    answer: str, sources: list[dict], evidence: dict[int, str] | None = None
) -> GroundingResult:
    """Check each cited sentence against the text of the sources it cites.

    ``evidence`` maps a source index to the full text the model was given for it (a scraped page).
    Sources without an entry are judged by their title and search snippet.
    """
    claims = extract_claims(answer)
    if not claims:
        return GroundingResult(score=0.0, label="no-claims")

    evidence = evidence or {}
    text_of = {
        s.get("index", 0): " ".join(
            filter(None, (s.get("title"), s.get("snippet"), evidence.get(s.get("index", 0))))
        )
        for s in sources
    }

    for claim in claims:
        cited_text = " ".join(text_of.get(index, "") for index in claim.cited_sources)
        claim.missing_numbers = sorted(
            _numbers(claim.text) - numbers_in(cited_text, spelled_out=True)
        )
        claim.grounded = (
            not claim.missing_numbers and word_overlap(claim.text, cited_text) >= SUPPORTED_OVERLAP
        )
        for index in claim.cited_sources:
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
    )
