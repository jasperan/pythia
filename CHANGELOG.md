# Changelog

## 1.0.0

### Added

- A web interface at the server's address, with each source in the margin next to the sentence that
  cites it. Works on phones, in light and dark.
- Threads survive a reload and can be bookmarked.
- Everything works with the keyboard, and screen readers hear progress, page changes and doubted citations.
- `evals/` measures answers, memory and citations.
- `pythia ask` for answers in the terminal and `pythia doctor` for finding what is misconfigured.
- Research runs on the server and can be left, found again and stopped.
- A map of everything remembered.
- Citations open the page at the passage they rest on.
- Every setting can be given as an environment variable.
- `docker compose --profile app up` runs the whole application, and `install.sh` sets it up.

### Changed

- A similar question is only answered from memory if the language model agrees that it wants the same
  answer. Before, a question about Python 3.13 could get the answer about 3.12. A declined match is
  shown with the reason and can be opened.
- Stored answers expire: after 30 days, or 24 hours for questions about something current.
- Reports are reviewed sentence by sentence. Only those that do not match their source are changed, where before the whole report was rewritten or replaced by a list of excerpts.
- Questions are answered from the top pages in full, not from search snippets.
- Search results are ranked by how well they fit the question, and unrelated ones dropped.
- Searches go out one at a time, so that search engines block an instance less often.
- The citation check compares sentences with a passage instead of the whole page, and figures along
  with their unit and the words around them.
- A report says so when most of its searches found nothing, and names the search engines that refused.
- The container image installs the locked dependency versions. Playwright is no longer among them.
- The research log is written to `.pythia/research/LOG.md` instead of the project's `CHANGELOG.md`.
- The database schema is applied on startup. `setup_schema.sql` and `migrations/` are gone.

### Fixed

- Ollama was left at its default context of 4,096 tokens, so most of what research had read was
  silently cut off.
- Ollama's conversational sampling defaults were used, including a penalty for repeating a name or a
  citation.
- An unavailable database stopped every search. Now answers are just not remembered.
- Error pages, CAPTCHAs and PDF files were read as if they were the article.
- Specific questions often found nothing. Yahoo, Mwmbl, Mojeek and the full text of Wikipedia are now
  searched as well.
- A long question was sent to the search engines word for word, which found little. Now its gist is
  searched for and shown.
- An answer that opens with having found nothing is no longer remembered.
- A model stuck repeating itself went on until its context was full.
- Answers from searches without results were stored and served again.
- Follow-up questions were searched, answered and stored without their context.
- A finished report was lost when the database was down.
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
- Pages are fetched from the address that was checked, so a host name cannot switch to a private one
  in between.
