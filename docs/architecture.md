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

Which engines are asked matters more than anything else here. With the first selection, most of the
benchmark questions found nothing at all and 5% were answered correctly. Adding Yahoo and Wikipedia's
own full-text search brought that to 74%. `searxng/settings.yml` has the list.

Searches go out one at a time and in the language of the question. Bursts from one address are what
makes search engines refuse it.

Answers that cite nothing, that failed, or that came from an empty search are never stored.

## When memory is allowed to answer

Similarity alone cannot tell "Python 3.12" from "Python 3.13". A stored question answers a new one
only if it passes three steps:

1. **Shortlist.** Cosine similarity of at least 0.75, with an exact scan of all stored vectors.
2. **Rules.** Both have the same numbers, agree on negation, contain no opposites (enable and
   disable), and keep their direction ("Celsius to Fahrenheit").
3. **Judge.** Questions with the same words in them are the same. For others, the language model
   names the difference and decides whether one answer would serve both. Any doubt or failure counts
   as different. What it names is the reason shown when a close match is declined.

Step 3 used to be a cross-encoder trained on duplicate questions. It recognised a third as many
rephrasings and still confused names, "Java" with "JavaScript" for one. The model takes about 2
seconds, and the web search is already running meanwhile.

Answers also expire: after 30 days, or after one for questions about news, prices or anything
"latest". An answer from a different model than the one selected is not reused either.

`python evals/cache_accuracy.py` measures the whole policy.

There is no vector index. An exact scan has perfect recall and takes 6 ms for 1,000 rows, 57 ms for
10,000 and 281 ms for 50,000. A personal instance will take years to need one.

## Checking citations

The answer is split into sentences. Each one that cites a source is compared with the text the model
was given. One passage of about 600 characters has to contain at least 35% of the sentence's content
words, and every figure has to stand near the same words and beside the same unit as in the source. A
page that says "12 hours" somewhere does not back up "12 dollars".

Checking against the whole page instead, as the first version did, let through 96% of figures swapped
for another one from the same page. Now it is 21%.

Embedding similarity was tried and is worse at this (AUC 0.78 against 0.95 at telling the cited source
from another result), because everything on a topic is similar. `python evals/grounding_accuracy.py`
measures it.

In a research report the model then reviews the sentences this check could not match, each next to
the closest passage of its source. It is not shown the others: it objects to a third of the fair ones.
It returns the sentences that go too far with a corrected version. A correction that brings
in a number the source does not contain is discarded and the sentence removed.

## Storage

`src/pythia/resources/schema.sql` is applied on startup and safe to run again. There are four tables: answers,
history, research sessions, and findings. The database user is created by
`docker/oracle/create-user.sh` with rights to its own tables only.

Findings keep their embedding. New research recalls findings that resemble its question, and after its own rounds
compares the two for contradictions and updates.

## Reading pages

Pages are fetched with curl, never with a browser. A name is resolved once, refused if any of its
addresses is private, and the connection is pinned to the addresses that were checked. Every redirect
goes through the same. Responses are limited to 5 MB and 10 seconds.

## Untrusted text

Pages and snippets come from strangers and the model repeats them. The prompts tell the model to
ignore instructions in them, which helps and is not a guarantee. So the model has no tools, and the
interface assumes the worst: it builds the page from text nodes, links only to `http` and `https`,
and a content security policy blocks scripts, styles, and connections from anywhere else. Requests
with an unknown `Host` header are refused, so that a website cannot reach Pythia through DNS
rebinding.
