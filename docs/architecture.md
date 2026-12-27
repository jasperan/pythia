# Architecture

## Layout

| Path | What is there |
|---|---|
| `src/pythia/server/app.py` | HTTP API, server-sent events, web assets |
| `src/pythia/server/search.py` | One question: memory, web, answer, citation check |
| `src/pythia/server/research.py` | One research session: plan, rounds, report, review |
| `src/pythia/server/runs.py` | Research that outlives the request that started it |
| `src/pythia/server/oracle_cache.py` | Everything stored in the database |
| `src/pythia/server/question_match.py` | Whether two questions want the same answer |
| `src/pythia/server/grounding.py` | Whether a sentence is backed by the source it cites |
| `src/pythia/verification.py` | The model's review of a report, sentence by sentence |
| `src/pythia/web/` | The web interface, ES modules without a build step |
| `src/pythia/tui/`, `gotui/` | Terminal interfaces, clients of the same API |

`tests/test_architecture.py` enforces the import rules between these.

## Answering a question

The memory lookup and the web search start together, and the search is dropped if memory has the
answer. A follow-up such as "and in winter?" is first rewritten into a question that stands on its
own, because that is what gets searched, matched and stored.

Search results that have nothing to do with the question are dropped by embedding similarity. In 24 test searches every
relevant result scored 0.35 or more and 99% of results for other questions 0.29 or less, so the
limit is 0.3. The rest are ranked by that score, with a small bonus for the engines' first places. If hardly anything is left, the search is repeated with the key words alone.

Searches go out one at a time and in the language of the question. Bursts from one address are what
makes search engines refuse it.

Answers that cite nothing, that failed, or that came from an empty search are never stored.

## When memory is allowed to answer

Similarity alone cannot tell "Python 3.12" from "Python 3.13". A stored question answers a new one
only if it passes three steps:

1. **Shortlist.** Cosine similarity of at least 0.75, with an exact scan of all stored vectors.
2. **Rules.** Both have the same numbers, agree on negation, contain no opposites (enable and
   disable), and keep their direction ("Celsius to Fahrenheit").
3. **Judge.** A cross-encoder trained on duplicate questions reads both together. It has to be more
   certain when only one word differs, since that word is then the point.

`python evals/cache_accuracy.py` measures each step.

There is no vector index. An exact scan has perfect recall and takes 6 ms for 1,000 rows, 57 ms for
10,000 and 281 ms for 50,000. A personal instance will take years to need one.

## Checking citations

The answer is split into sentences. For each one that cites a source, two things are checked against
the text the model was given: every number has to occur, and at least 35% of the content words.
Embedding similarity was tried and is worse at this (78% against 95% at telling the cited source from
another result), because everything on a topic is similar. `python evals/grounding_accuracy.py`
measures it.

In a research report a model also reviews each cited sentence next to the closest passage of its
source. It returns the sentences that go too far with a corrected version. A correction that brings
in a number the source does not contain is discarded and the sentence removed.

## Storage

`src/pythia/resources/schema.sql` is applied on startup and safe to run again. There are four tables: answers,
history, research sessions, and findings. The database user is created by
`docker/oracle/create-user.sh` with rights to its own tables only.

Findings keep their embedding. New research recalls findings that resemble its question, and after its own rounds
compares the two for contradictions and updates.

## Untrusted text

Pages and snippets come from strangers and the model repeats them. The prompts tell the model to
ignore instructions in them, which helps and is not a guarantee. So the model has no tools, and the
interface assumes the worst: it builds the page from text nodes, links only to `http` and `https`,
and a content security policy blocks scripts, styles, and connections from anywhere else. Requests
with an unknown `Host` header are refused, so that a website cannot reach Pythia through DNS
rebinding.
