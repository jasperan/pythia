"""How well does the citation check tell a cited source from another one?

    python evals/grounding_accuracy.py

`answers.jsonl` holds 24 answers written by qwen3.5:9b and the search results they were written
from. Each cited sentence is scored against the source it cites, against the uncited results of the
same search, and against the results of another question. The first should pass, the last should not.
Uncited results of the same search are the hard case, and some of them do say the same thing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pythia import embeddings
from pythia.server import grounding

DATA = Path(__file__).parent / "data" / "answers.jsonl"


def text(source: dict) -> str:
    return f"{source['title']} {source['snippet']}"


def main() -> None:
    answers = [json.loads(line) for line in DATA.open()]
    # Each row: word overlap, embedding similarity
    cited, same_search, elsewhere = [], [], []
    for position, answer in enumerate(answers):
        sources = {s["index"]: text(s) for s in answer["sources"]}
        others = [text(s) for s in answers[(position + 5) % len(answers)]["sources"]]
        for claim in grounding.extract_claims(answer["answer"]):

            def score(texts: list[str], claim: str = claim.text) -> list[tuple[float, float]]:
                overlap = [grounding.word_overlap(claim, t) for t in texts]
                return list(zip(overlap, embeddings.similarities(claim, texts), strict=True))

            own = [sources[i] for i in claim.cited_sources if i in sources]
            rest = [t for i, t in sources.items() if i not in claim.cited_sources]
            cited.append(score([" ".join(own)])[0])
            same_search += score(rest)
            elsewhere += score(others)

    cited, same_search, elsewhere = map(np.array, (cited, same_search, elsewhere))
    bar = grounding.SUPPORTED_OVERLAP
    print(f"{len(cited)} cited sentences, passing at a word overlap of {bar} or more\n")
    print("| Compared with | Passes |\n|---|---:|")
    for name, rows in (
        ("the source it cites", cited),
        ("another result of the same search", same_search),
        ("a result for another question", elsewhere),
    ):
        print(f"| {name} | {(rows[:, 0] >= bar).mean():.1%} |")

    print("\nChance that the cited source outscores another result of the same search:")
    for column, name in enumerate(("word overlap", "embedding similarity")):
        wins = (cited[:, column][:, None] > same_search[:, column][None, :]).mean()
        print(f"- {name}: {wins:.1%}")


if __name__ == "__main__":
    main()
