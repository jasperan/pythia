<h1 align="center">Pythia</h1>

<p align="center">
  Self-hosted answers from the web, with every source beside the sentence it backs up.<br>
  Runs on your own hardware with a local model. No accounts, no API keys, no telemetry.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#what-is-different">What is different</a> ·
  <a href="#measured">Measured</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/answer-dark.webp">
  <img src="docs/images/answer-light.webp" alt="An answer in Pythia. Each cited source sits in the margin, level with the sentence that cites it.">
</picture>

## Quick start

You need Docker, about 25 GB of disk, and preferably an NVIDIA GPU with 8 GB of memory.

```bash
git clone https://github.com/jasperan/pythia.git
cd pythia
./install.sh
```

Then open <http://localhost:8900>. The first start downloads a language model, a search engine and a
database, so give it a while. Everything listens on your own machine only.

Already running Ollama? `./install.sh --dev` starts only the search engine and the database in Docker,
and installs Pythia next to your Ollama with [uv](https://docs.astral.sh/uv/).

## What is different

**You can check it at a glance.** Sources sit in the margin next to the sentences that cite them, not
in a list you have to match up by number. Point at a citation to see the passage it rests on. Follow
it, and the page opens scrolled to that passage. A sentence whose source does not mention its
figures, or shares too few of its words, is underlined and the note says why.

**It remembers, and knows when it should not.** Ask something again in other words and the answer
comes from memory in a fraction of a second. Most semantic caches decide that by similarity alone,
which is how "What is new in Python 3.12?" gets served as the answer about 3.13. Pythia checks numbers, negations
and opposites, then has a second model judge whether both questions want the same answer. When it
declines a close match, it tells you which one and why.

<img src="docs/images/near-miss.webp" alt="Pythia declining a similar stored question because the numbers differ">

**Research builds on research.** In research mode it splits the question up, searches and reads in
rounds until it sees no gaps, writes a report, and then reviews that report one cited sentence at a
time, correcting or removing what the sources do not say. The findings are stored. Later research
recalls the related ones and points out what has changed since. A run belongs to the server, so
closing the tab does not stop it.

<img src="docs/images/report.webp" alt="A research report with contents on the left and sources in the margin">

**You can see what it knows.** The memory page maps every stored answer and finding by meaning.

<img src="docs/images/memory.webp" alt="A map of stored questions, with related ones close together">

## Other ways in

```bash
pythia ask "How do heat pumps work in the cold?"   # an answer in the terminal
pythia query "..." | jq .answer                    # the same as JSON, for scripts
pythia research "RISC-V versus ARM for edge AI"    # a full report as JSON
pythia search                                      # full-screen terminal interface
pythia doctor                                      # what is not working, and how to fix it
```

The server speaks plain HTTP with server-sent events:

```bash
curl -N localhost:8900/search -H 'content-type: application/json' -d '{"query": "Who built the Parthenon?"}'
```

Interactive API documentation is at <http://localhost:8900/docs>. There is also a second terminal
client written in Go in [`gotui/`](gotui/README.md).

## Measured

Both evaluations are in [`evals/`](evals/) and run with one command.

**Does the cache answer the wrong question?** 200 question pairs, written by an author who had not
seen the rules, and not looked at until the rules were final. Only pairs that mean the same should be
served from memory.

| Share served from memory | Means the same | Another number or version | Opposite meaning | Another name | Another intent |
|---|---:|---:|---:|---:|---:|
| Cosine similarity ≥ 0.85, a common setting | 60% | 60% | 68% | 30% | 2% |
| **Pythia** | **48%** | **2%** | **2%** | **12%** | **0%** |

It gives up some hits to avoid most wrong ones. Swapped names ("Java" for "JavaScript") remain the
weak spot. On 40,430 human-labelled Quora pairs, 26.6% of what the similarity threshold serves is
wrong, against 5.1% for Pythia.

**Does the citation check work?** On 131 cited sentences from 24 real answers, 93% matched the source
they cite. Against a different result of the same search, 11% did. It compares words and numbers. That
catches a figure the source never mentions, but not a sentence that uses the right words to say
the wrong thing.

**How fast is it?** With qwen3.5:9b on an NVIDIA A10 shared with other work, the median answer took
14 s from the web and under 0.1 s from memory. Research took 7 to 9 minutes.

## How it works

```mermaid
flowchart LR
  Q[Question] --> M{Same question<br>in memory?}
  M -- yes --> A[Answer]
  M -- no --> S[SearXNG] --> F[Drop unrelated<br>results] --> L[Local model<br>writes and cites] --> C[Check every<br>citation] --> A
  A -. stored .-> O[(Oracle AI Database)]
  O -.-> M
```

- [SearXNG](https://github.com/searxng/searxng) queries public search engines without an API key.
- [Ollama](https://ollama.com) runs the model. OCI Generative AI works too, see
  [`oci-genai/`](oci-genai/README.md).
- [Oracle AI Database Free](https://www.oracle.com/database/free/) holds answers, findings and their
  vectors in one place, so a lookup is one SQL query. If it is down, Pythia still answers but does
  not remember.
- Two small models on the CPU compare questions: `all-MiniLM-L6-v2` shortlists, and
  `quora-distilroberta-base` decides.

The web interface is plain HTML, CSS and JavaScript with no build step, and loads nothing from other
sites. [The architecture notes](docs/architecture.md) explain the design and its limits.

## Configuration

Settings live in [`pythia.yaml`](pythia.yaml). Each can be overridden by an environment variable
named after its section and key.

| Variable | Default | |
|---|---|---|
| `PYTHIA_OLLAMA_MODEL` | `qwen3.5:9b` | Any model Ollama can run. Larger ones write better reports. |
| `PYTHIA_OLLAMA_NUM_CTX` | `16384` | Context window. Research needs at least this much. |
| `PYTHIA_ORACLE_CACHE_MAX_AGE_HOURS` | `0` | Ignore stored answers older than this. `0` keeps them for good. |
| `PYTHIA_ORACLE_CACHE_VERIFY` | `true` | `false` goes back to similarity alone. |
| `PYTHIA_RESEARCH_MAX_ROUNDS` | `3` | More rounds, longer and deeper research. |
| `PYTHIA_SERVER_ALLOWED_HOSTS` | `localhost,127.0.0.1` | Host names Pythia answers to. |

## Privacy and limits

- Your questions go to the public search engines SearXNG asks, and pages are fetched from your
  address. Nothing else leaves your machine.
- There is no login. Pythia listens on localhost only. To reach it from elsewhere, put a reverse proxy
  with authentication in front and add its name to `PYTHIA_SERVER_ALLOWED_HOSTS`.
- Search engines sometimes rate-limit a SearXNG instance, which means fewer results.
  `pythia doctor` shows which ones are refusing.
- It searches web pages only. For images, video, or your own files,
  [Vane](https://github.com/ItzCrazyKns/Vane) is a good choice.

## The name

The Pythia was the priestess who spoke for the oracle at Delphi. Her answers were famous for sounding
certain. One of the maxims carved at the temple warned that certainty brings ruin, which is why this one shows its sources.

## License

[MIT](LICENSE). The Commissioner typeface is under the
[SIL Open Font License](src/pythia/web/static/fonts/OFL.txt).
