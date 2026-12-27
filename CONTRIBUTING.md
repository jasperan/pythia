# Contributing

```bash
./install.sh --dev             # Oracle and SearXNG in Docker, Pythia in .venv
set -a; . ./.env; set +a       # the generated database password
uv run pythia doctor
uv run pythia serve
```

This expects Ollama on the host with `ollama pull qwen3.5:9b`. Changes to `src/pythia/web/` show up on
reload.

Before opening a pull request:

```bash
uv run pytest
uv run ruff check src tests evals && uv run ruff format --check src tests evals
uv run vulture src
node --test "tests/web/*.test.mjs"
(cd gotui && go vet ./... && go test ./...)
```

If you change `question_match.py` or `grounding.py`, run the matching script in `evals/` and include
its output. Do not tune against `cache_pairs_blind.tsv`: once rules have been fitted to it, it
measures nothing.
