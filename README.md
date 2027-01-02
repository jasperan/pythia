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

You need Docker, 25 GB of disk, 8 GB of memory, and an NVIDIA GPU with 8 GB. Without a GPU it needs
16 GB of memory, and an answer takes minutes instead of seconds. A smaller model helps there:
`PYTHIA_OLLAMA_MODEL=qwen3.5:4b ./install.sh`.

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
in a list you have to match up by number. Point at a citation to see the passage it rests on, or tap it
on a phone. Follow it, and the page opens scrolled to that passage. A sentence whose words or figures
cannot be found in its source is underlined, and the note says what is missing.

**It remembers, and knows when it should not.** Ask something again in other words and the answer
comes from memory in under a second. Most semantic caches decide that by similarity alone,
which is how the fall of the Roman Republic gets served as the fall of the Roman Empire. Pythia
compares numbers, negations and opposites, then asks the language model whether both questions want
the same answer. When it declines a close match, it says which one and why, and offers it to you.

<img src="docs/images/near-miss.webp" alt="Asked about the Roman Empire, Pythia declines what it remembers about the Roman Republic, says so, and answers from the web">

**Research builds on research.** In research mode it splits the question up, searches and reads in
rounds until it sees no gaps, and writes a report. Sentences that do not match their source get a
second look and are corrected or removed. If most searches came back empty, the report says that
first. The findings are stored. Later research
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

With `qwen3.5:9b` on an NVIDIA A10 that was busy with other work. The scripts are in
[`evals/`](evals/).

**Are the answers right?** 50 questions from OpenAI's
[SimpleQA](https://openai.com/index/introducing-simpleqa/), which collects facts that models tend to
get wrong. Copies of the test were kept out of the search results. The model did the marking, and we
read all 50 marks: one was too kind and one too harsh.

| | Correct | Wrong | Says it found nothing |
|---|---:|---:|---:|
| `qwen3.5:9b` alone | 4% | 96% | 0% |
| **With Pythia** | **74%** | **16%** | **10%** |

**Does memory answer the wrong question?** 200 question pairs by an author who had not seen the
rules, and never used to improve them. Only pairs that mean the same should be served from memory.

| Share served from memory | Means the same | Another number or version | Opposite meaning | Another name | Another intent |
|---|---:|---:|---:|---:|---:|
| Cosine similarity ≥ 0.85, a common setting | 60% | 60% | 68% | 30% | 2% |
| **Pythia** | **75%** | **0%** | **0%** | **0%** | **0%** |

A rephrasing it does not recognise costs one web search. The categories have 40 pairs each, so 0%
means rare, not never. The smaller `qwen3.5:4b` gets 70% and the same zeros.

**Does the citation check work?** Partly, and it helps to know how far. Of 234 cited sentences in 30
answers, 88% pass. Swap a figure for another one from the same page, and 21% still do. It compares
words and figures, not meaning: a sentence that uses the right words to say the wrong thing passes.

**How fast is it?** An answer from the web starts after about 6 seconds and is complete after 16. The
same question again takes under 0.1 seconds, a rephrased one under a second. Research takes 7 to 9 minutes.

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
  [`oci-genai/`](oci-genai/README.md). Muse-Glimmer is another option, see
  [Muse-Glimmer](#muse-glimmer).
- [Oracle AI Database Free](https://www.oracle.com/database/free/) holds answers, findings and their
  vectors in one place, so a lookup is one SQL query. If it is down, Pythia still answers but does
  not remember.
- `all-MiniLM-L6-v2`, a small embedding model on the CPU, finds similar questions and ranks search
  results. The language model has the last word on whether two questions are the same.

The web interface is plain HTML, CSS and JavaScript with no build step, and loads nothing from other
sites. [The architecture notes](docs/architecture.md) explain the design and its limits.

## Configuration

Settings live in [`pythia.yaml`](pythia.yaml). Each can be overridden by an environment variable
named after its section and key.

| Variable | Default | |
|---|---|---|
| `PYTHIA_OLLAMA_MODEL` | `qwen3.5:9b` | Any model Ollama can run. Larger ones write better reports. |
| `PYTHIA_OLLAMA_NUM_CTX` | `16384` | Context window. Research needs at least this much. |
| `PYTHIA_ORACLE_CACHE_MAX_AGE_HOURS` | `720` | Look things up again after this long. `0` never does. |
| `PYTHIA_ORACLE_CACHE_MAX_AGE_HOURS_TIMELY` | `24` | The same for questions about news, prices or "latest". |
| `PYTHIA_ORACLE_CACHE_VERIFY` | `true` | `false` goes back to similarity alone. |
| `PYTHIA_RESEARCH_MAX_ROUNDS` | `3` | More rounds, longer and deeper research. |
| `PYTHIA_SERVER_ALLOWED_HOSTS` | `localhost,127.0.0.1` | Host names Pythia answers to. |

### Muse-Glimmer

[Muse-Glimmer 1.5 30B](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR) is a
text-only reasoning model that Pythia can use instead of Ollama. It needs its own server: ExLlamaV3
through TabbyAPI, with about 8.7 GB of free GPU memory. Add `--served-model-name muse-glimmer --port 8020 --disable-auth true --max-seq-len 32768` to the model page's TabbyAPI start command, and keep it on `127.0.0.1`, because it has no login. It does not run in Ollama or llama.cpp, and
has no embeddings; Pythia's own embedding model is unchanged. Ollama stays the default.

Choose it with `backend: muse` in `pythia.yaml`, or `pythia serve --backend muse`:

```yaml
backend: muse

muse:
  base_url: "http://127.0.0.1:8020/v1"
  model: "muse-glimmer"
```

The URL can also be set with `PYTHIA_MUSE_BASE_URL`. The defaults are a 600 s read timeout,
`max_tokens` 4096 and `reasoning_effort: low`; the server applies its own sampling settings. The model
thinks before answering, and thinking counts against `max_tokens`, so a smaller budget can end with
no answer at all; Pythia reports that as an error instead of an empty reply.
`pythia doctor --backend muse` checks the server.

## Privacy and limits

- Your questions go to the public search engines SearXNG asks, and pages are fetched from your
  address, presenting themselves as Chrome because many sites turn away anything else. Nothing else
  leaves your machine.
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
