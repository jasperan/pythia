"""Are the answers right, and does searching help?

    python evals/answer_accuracy.py --questions 40 [--out answers.jsonl]

Asks questions from SimpleQA (short factual questions with one known answer, chosen by OpenAI because
models tend to get them wrong) twice: to the model alone, and through Pythia with an empty memory.
The same local model marks both against the known answer, so read the --out file before you
quote a number. Results depend on which search engines answer on the day.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import random
import time
import urllib.request
from collections import Counter

from pythia import embeddings
from pythia.config import load_config, resolve_config_path
from pythia.server.ollama import OllamaClient
from pythia.server.oracle_cache import CacheLookup
from pythia.server.search import EventType, SearchOrchestrator
from pythia.server.searxng import SearchResult, SearxngClient

DATA = "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv"

GRADER = """You mark an answer to a factual question. You are given the known correct answer, which is always right.
Decide in this order:
1. "not attempted": the answer says it found nothing, cannot say or does not know what was asked, and gives no answer of its own.
2. "correct": the answer it settles on means the same as the correct answer. Wording, more detail and rounding do not matter.
3. "incorrect": it settles on something else.
Return a JSON object: {"given": "<what the answer settles on, or nothing>", "mark": "not attempted" | "correct" | "incorrect"}"""


class NoMemory:
    """Remembers nothing, so that every question goes to the web and your memory stays yours."""

    async def lookup(self, *_, **__) -> CacheLookup:
        return CacheLookup(None, "")

    async def store(self, *_, **__) -> None:
        return None

    record_search = attach_suggestions = store


class HonestSearch(SearxngClient):
    """Leaves out copies of the test itself, which several sites publish with the answers."""

    async def search(self, query: str, *args, **kwargs) -> list[SearchResult]:
        results = await super().search(query, *args, **kwargs)
        opening = " ".join(query.lower().split())[:50]
        return [
            r
            for r in results
            if "huggingface.co" not in r.url
            and "simpleqa" not in f"{r.url} {r.title}".lower()
            and opening not in " ".join(f"{r.title} {r.snippet}".lower().split())
        ]


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=int, default=40)
    parser.add_argument("--out", help="write every question, answer and mark to this file")
    args = parser.parse_args()

    config = load_config(resolve_config_path() or "")
    llm = OllamaClient(config.ollama.base_url, config.ollama.model, num_ctx=config.ollama.num_ctx)
    searxng = HonestSearch(
        config.searxng.base_url,
        max_results=config.searxng.max_results,
        similarity=embeddings.similarities,
    )
    pythia = SearchOrchestrator(llm, NoMemory(), searxng)

    with urllib.request.urlopen(DATA, timeout=60) as response:
        rows = list(csv.DictReader(io.TextIOWrapper(response, "utf-8")))
    sample = random.Random(1).sample(rows, args.questions)

    async def mark(row: dict, answer: str) -> str:
        prompt = (
            f"Question: {row['problem']}\nCorrect answer: {row['answer']}\nAnswer: {answer[:4000]}"
        )
        return json.loads(await llm.generate(GRADER, prompt, json_mode=True))["mark"]

    marks: dict[str, Counter] = {"model alone": Counter(), "Pythia": Counter()}
    results = []
    for row in sample:
        question = row["problem"]
        alone = await llm.generate(
            "Answer briefly. If you do not know, say so instead of guessing.", question
        )
        started = time.monotonic()
        answer, failed = "", ""
        async for event in pythia.search(question, deep=True):
            if event.event_type == EventType.TOKEN:
                answer += event.data["content"]
            elif event.event_type == EventType.DONE:
                failed = event.data.get("error", "")
        result = {
            "question": question,
            "correct": row["answer"],
            "alone": alone,
            "alone_mark": await mark(row, alone),
            "pythia": answer or failed,
            "pythia_mark": await mark(row, answer) if answer else "not attempted",
            "seconds": round(time.monotonic() - started, 1),
            "engines_refusing": searxng.unresponsive,
        }
        marks["model alone"][result["alone_mark"]] += 1
        marks["Pythia"][result["pythia_mark"]] += 1
        results.append(result)
        if args.out:
            with open(args.out, "a") as out:
                out.write(json.dumps(result) + "\n")

    print(f"{len(sample)} questions, {config.ollama.model}")
    print("engines refusing at the end:", ", ".join(searxng.unresponsive) or "none")
    print("\n| | Correct | Wrong | Not attempted |\n|---|---:|---:|---:|")
    for name, tally in marks.items():
        shares = (tally[m] / len(sample) for m in ("correct", "incorrect", "not attempted"))
        print(f"| {name} | " + " | ".join(f"{share:.0%}" for share in shares) + " |")
    await llm.close()


if __name__ == "__main__":
    asyncio.run(main())
