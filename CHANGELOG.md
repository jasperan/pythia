# Changelog

## 1.0.0

### Added

- A web interface at the server's address, with each source in the margin next to the sentence that
  cites it. Works on phones, in light and dark.
- `pythia ask` for answers in the terminal and `pythia doctor` for finding what is misconfigured.
- Research runs on the server and can be left, found again and stopped.
- A map of everything remembered.
- Citations open the page at the passage they rest on.
- Every setting can be given as an environment variable.
- `docker compose --profile app up` runs the whole application, and `install.sh` sets it up.

### Changed

- A similar question is only answered from memory if a second check agrees that it wants the same
  answer. Before, a question about Python 3.13 could get the answer about 3.12.
- Reports are reviewed one cited sentence at a time. Only sentences that go beyond their sources are
  changed, where before the whole report was rewritten or replaced by a list of excerpts.
- Questions are answered from the top pages in full, not from search snippets.
- Search results are ranked by how well they fit the question, and unrelated ones dropped.
- Searches go out one at a time, so that search engines block an instance less often.
- The citation check compares numbers and reports each sentence separately.
- The research log is written to `.pythia/research/LOG.md` instead of the project's `CHANGELOG.md`.
- The database schema is applied on startup. `setup_schema.sql` and `migrations/` are gone.

### Fixed

- Ollama was left at its default context of 4,096 tokens, so most of what research had read was
  silently cut off.
- Ollama's conversational sampling defaults were used, including a penalty for repeating a name or a
  citation.
- An unavailable database stopped every search. Now answers are just not remembered.
- Error pages, CAPTCHAs and PDF files were read as if they were the article.
- Bing was listed in the SearXNG settings but never enabled.
- Answers from searches without results were stored and served again.
- Follow-up questions were matched and stored without their context.
- The corrected version of a report was not what clients received.
- Continuing or refining research could lose sources or reuse their numbers.
- Questions took seconds to embed on machines with many busy cores.
- `serve` ignored the host and port in `pythia.yaml`.
- Exporting history from the terminal interface always failed.
- Skills were triggered by parts of words.

### Removed

- `embed --store`, which put texts without an answer into the cache.

### Security

- The database account has rights to its own tables only.
- Requests for unknown host names are refused, which stops DNS rebinding.
