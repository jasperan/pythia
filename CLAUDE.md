# Pythia
Self-hosted AI search: SearXNG + Ollama (or OCI GenAI) + Oracle AI Vector Search cache. FastAPI service, Typer CLI, Textual TUI, Go TUI in `gotui/` (Python 3.12, `src/` layout).
Tests: `.venv/bin/pytest`. Lint: `.venv/bin/ruff check src tests`, `.venv/bin/ruff format --check src tests`, `.venv/bin/vulture src`.
If browser fetching is ever added to the scraper, pass `real_chrome=True` and inject `chromium_sandbox=True` into the session's `_browser_options` before it starts: scrapling never sets it, so Playwright appends `--no-sandbox`.
