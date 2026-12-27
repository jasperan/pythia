"""How often does the semantic cache answer the wrong question?

    python evals/cache_accuracy.py            # 470 labelled search questions, seconds
    python evals/cache_accuracy.py --quora    # plus 40,430 human-labelled Quora pairs, minutes

Every pair is a question that is already cached and a new question. "Served" means the cache would
have answered the new question with the stored answer.

`cache_pairs` was used to design the rules. `cache_pairs_blind` was written by an author who saw
neither the rules nor the first set, and was not looked at until the policy was final, so it is the
number to trust. The Quora pairs set the verifier's thresholds and come from the source it was trained
on.
"""

from __future__ import annotations

import argparse
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from pythia.embeddings import MODEL_NAME
from pythia.server import question_match as qm

DATA = Path(__file__).parent / "data"
QUORA_URL = (
    "https://huggingface.co/datasets/nyu-mll/glue/resolve/refs%2Fconvert%2Fparquet/"
    "qqp/validation/0000.parquet"
)
KINDS = ("same", "number", "opposite", "entity", "intent")


def cosine(model: SentenceTransformer, left: list[str], right: list[str]) -> np.ndarray:
    a = model.encode(left, normalize_embeddings=True, batch_size=256)
    b = model.encode(right, normalize_embeddings=True, batch_size=256)
    return (a * b).sum(axis=1)


def served(left, right, similarity, verifier) -> dict[str, np.ndarray]:
    """Which pairs each policy would serve from the cache."""
    shortlist = similarity >= 0.75
    rules = np.zeros(len(left), dtype=bool)
    scores = np.zeros(len(left))
    index = np.flatnonzero(shortlist)
    norm = [(qm._normalize(left[i]), qm._normalize(right[i])) for i in index]
    rules[index] = [not qm._rule_conflict(a, b) for a, b in norm]
    scores[index] = verifier.predict([(right[i], left[i]) for i in index], batch_size=128)
    required = np.ones(len(left))
    required[index] = [qm._required_score(a, b) for a, b in norm]
    return {
        "cosine >= 0.85 (common default)": similarity >= 0.85,
        "cosine >= 0.95": similarity >= 0.95,
        "cosine >= 0.85 + rules": (similarity >= 0.85) & rules,
        "cosine >= 0.75 + cross-encoder >= 0.5": shortlist & (scores >= 0.5),
        "Pythia: shortlist, rules, calibrated cross-encoder": shortlist
        & rules
        & (scores >= required),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quora", action="store_true", help="also run the Quora pairs")
    parser.add_argument("--errors", action="store_true", help="list the pairs Pythia gets wrong")
    args = parser.parse_args()

    embedder = SentenceTransformer(MODEL_NAME)
    verifier = CrossEncoder(qm.VERIFIER_MODEL)

    for name in ("cache_pairs", "cache_pairs_blind"):
        report_labelled(name, embedder, verifier, show_errors=args.errors)
    if args.quora:
        report_quora(embedder, verifier)


def report_labelled(name: str, embedder, verifier, *, show_errors: bool) -> None:
    rows = [
        line.split("\t")
        for line in (DATA / f"{name}.tsv").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    kinds = np.array([r[0] for r in rows])
    left, right = [r[1] for r in rows], [r[2] for r in rows]
    similarity = cosine(embedder, left, right)
    policies = served(left, right, similarity, verifier)

    print(f"\n{name} (n = {len(rows)}): share served from the cache, only `same` should be\n")
    print("| Policy | " + " | ".join(KINDS) + " |")
    print("|---|" + "---:|" * len(KINDS))
    for name, ok in policies.items():
        cells = " | ".join(f"{ok[kinds == kind].mean():.0%}" for kind in KINDS)
        print(f"| {name} | {cells} |")

    if show_errors:
        final = list(policies.values())[-1]
        for i in np.flatnonzero(final != (kinds == "same")):
            print(f"{kinds[i]:9s} {similarity[i]:.2f}  {left[i]!r} / {right[i]!r}")


def report_quora(embedder, verifier) -> None:
    import pyarrow.parquet as pq

    path = Path(tempfile.gettempdir()) / "pythia-qqp-validation.parquet"
    if not path.exists():
        urllib.request.urlretrieve(QUORA_URL, path)
    table = pq.read_table(path).to_pydict()
    left, right = table["question1"], table["question2"]
    duplicate = np.array(table["label"]) == 1
    policies = served(left, right, cosine(embedder, left, right), verifier)
    print(f"\nQuora Question Pairs, validation split (n = {len(left):,})\n")
    print("| Policy | Duplicates served | Served answers that were wrong |")
    print("|---|---:|---:|")
    for name, ok in policies.items():
        print(f"| {name} | {ok[duplicate].mean():.1%} | {(~duplicate[ok]).mean():.1%} |")


if __name__ == "__main__":
    main()
