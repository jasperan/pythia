"""How well does the citation check tell a good citation from a bad one?

    PYTHIA_ORACLE_PASSWORD=... python evals/grounding_accuracy.py [--errors]

Runs on the answers in your own memory, because it needs the page text they were written from and
that is not ours to publish. Every cited sentence is checked three times:

- against the source it cites, which should pass
- against each other page read for the same question, which mostly should not
- with a figure replaced by another figure from the cited source, which should not
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re

import oracledb

from pythia.config import load_config, resolve_config_path
from pythia.server.grounding import extract_claims, numbers_in, verify_grounding


async def load_answers() -> list[tuple[str, list[dict]]]:
    config = load_config(resolve_config_path() or "").oracle
    oracledb.defaults.fetch_lobs = False
    async with oracledb.connect_async(
        user=config.user, password=config.password, dsn=config.dsn
    ) as connection:
        rows = await connection.fetchall("SELECT answer, sources FROM pythia_cache ORDER BY id")
    return [(answer, json.loads(sources)) for answer, sources in rows]


def passes(sentence: str, cited: list[dict]) -> bool:
    citation = "".join(f"[{s['index']}]" for s in cited)
    evidence = {s["index"]: s["evidence"] for s in cited if "evidence" in s}
    claims = verify_grounding(f"{sentence.rstrip('.')} {citation}.", cited, evidence).claims
    return all(claim.grounded for claim in claims)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--errors", action="store_true", help="list cited sentences that fail")
    args = parser.parse_args()
    rng = random.Random(4)

    results: dict[str, list[bool]] = {"cited": [], "other page": [], "wrong figure": []}
    answers = asyncio.run(load_answers())
    for answer, sources in answers:
        by_index = {s["index"]: s for s in sources}
        for claim in extract_claims(answer):
            cited = [by_index[i] for i in claim.cited_sources if i in by_index]
            if not cited:
                continue
            results["cited"].append(passes(claim.text, cited))
            if args.errors and not results["cited"][-1]:
                print("-", claim.text)
            for source in sources:
                if "evidence" in source and source not in cited:
                    results["other page"].append(passes(claim.text, [source]))

            own = sorted(numbers_in(claim.text))
            text = " ".join(f"{s['title']} {s['snippet']} {s.get('evidence', '')}" for s in cited)
            replacements = sorted(numbers_in(text) - set(own))
            for number in own[:2]:
                figure = re.search(rf"(?<![\d.,]){re.escape(number)}(?![\d.,]*\d)", claim.text)
                if figure and replacements:
                    wrong = rng.choice(replacements)
                    text = claim.text[: figure.start()] + wrong + claim.text[figure.end() :]
                    results["wrong figure"].append(passes(text, cited))

    print(f"{len(answers)} answers\n\n| Checked against | Checks | Pass |\n|---|---:|---:|")
    for name, outcome in results.items():
        print(f"| {name} | {len(outcome)} | {sum(outcome) / max(1, len(outcome)):.1%} |")


if __name__ == "__main__":
    main()
