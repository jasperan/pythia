"""How often does the semantic cache answer the wrong question?

    python evals/cache_accuracy.py                      # 480 labelled pairs, a few minutes on a GPU
    python evals/cache_accuracy.py --model qwen3.5:4b   # with another judge
    python evals/cache_accuracy.py --errors             # list what it gets wrong

Every pair is a question that is already stored and a new question. "Served" means the cache would
have answered the new question with the stored answer. Pythia's row runs the code that ships.

`cache_pairs` was used to design the rules and the prompt. `cache_pairs_blind` was written by an
author who saw neither, and was never used to choose anything, so it is the number to trust.
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from pythia import embeddings
from pythia.config import PythiaConfig
from pythia.server.ollama import OllamaClient
from pythia.server.question_match import compare

DATA = Path(__file__).parent / "data"
KINDS = ("same", "number", "opposite", "entity", "intent")
COMMON_THRESHOLD = 0.85


async def main() -> None:
    config = PythiaConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=config.ollama.model)
    parser.add_argument("--errors", action="store_true", help="list the pairs Pythia gets wrong")
    args = parser.parse_args()

    url = os.environ.get("PYTHIA_OLLAMA_BASE_URL", config.ollama.base_url)
    llm = OllamaClient(url, args.model, num_ctx=config.ollama.num_ctx)
    turn = asyncio.Semaphore(2)
    shortlist = config.oracle.cache_similarity_threshold

    async def served(stored: str, new: str, similarity: float) -> bool:
        if similarity < shortlist:
            return False
        async with turn:
            return (await compare(new, stored, llm)).same

    for name in ("cache_pairs", "cache_pairs_blind"):
        lines = (DATA / f"{name}.tsv").read_text().splitlines()
        rows = [line.split("\t") for line in lines if line and not line.startswith("#")]
        similarity = [embeddings.similarities(stored, [new])[0] for _, stored, new in rows]
        policies = {
            f"cosine similarity >= {COMMON_THRESHOLD}": [s >= COMMON_THRESHOLD for s in similarity],
            f"Pythia with {args.model}": await asyncio.gather(
                *(served(r[1], r[2], s) for r, s in zip(rows, similarity, strict=True))
            ),
        }
        print(f"\n{name} (n = {len(rows)}): share served, only `same` should be\n")
        print("| Policy | " + " | ".join(KINDS) + " |")
        print("|---|" + "---:|" * len(KINDS))
        for policy, decisions in policies.items():
            shares = []
            for kind in KINDS:
                of_kind = [d for r, d in zip(rows, decisions, strict=True) if r[0] == kind]
                shares.append(f"{sum(of_kind) / len(of_kind):.0%}")
            print(f"| {policy} | " + " | ".join(shares) + " |")
        if args.errors:
            for row, s, decision in zip(rows, similarity, decisions, strict=True):
                if decision != (row[0] == "same"):
                    print(f"{row[0]:9s} {s:.2f}  {row[1]!r} / {row[2]!r}")
    await llm.close()


if __name__ == "__main__":
    asyncio.run(main())
