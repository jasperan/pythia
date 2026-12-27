"""Markdown written by a research session: the corpus file and knowledge changes."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from pythia.provenance import ProvenanceRecord

if TYPE_CHECKING:
    from pythia.server.research import Finding

_EVOLUTION_MARKERS = {
    "contradiction": "CONTRADICTS",
    "update": "UPDATES",
    "confirmation": "CONFIRMS",
}


def evolution_lines(changes: list[dict], max_len: int = 200) -> list[str]:
    """Render knowledge-evolution changes as human-readable bullet lines."""
    lines: list[str] = []
    for change in changes[:5]:
        marker = _EVOLUTION_MARKERS[change["type"]]
        lines.append(f"- {marker} past finding: {str(change.get('past_finding', ''))[:max_len]}")
        lines.append(f"  New evidence: {str(change.get('new_finding', ''))[:max_len]}")
        if change.get("explanation"):
            lines.append(f"  Why: {str(change['explanation'])[:max_len]}")
    return lines


def write_corpus(
    directory: Path,
    *,
    query: str,
    report: str,
    findings: list[Finding],
    sources: list[dict],
    provenance: ProvenanceRecord,
    kind: str,
    directive: str | None = None,
    evolution: dict | None = None,
) -> str:
    """Write the report with everything it was built from. Returns the file path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("corpus.md" if kind == "research" else f"{kind}-corpus.md")

    lines = [
        f"# Research Corpus: {query}",
        "",
        f"- Slug: `{provenance.slug}`",
        f"- Type: `{kind}`",
        f"- Rounds: {provenance.rounds}",
        f"- Sources: {len(sources)}",
        f"- Verification: {provenance.verification_status}",
    ]
    if directive:
        lines.append(f"- Directive: {directive}")
    lines += ["", "## Final Report", "", report.strip()]
    if evolution and evolution.get("changes"):
        lines += ["", "## Knowledge Evolution", ""]
        lines += evolution_lines(evolution["changes"], max_len=300)

    lines += ["", "## Findings", ""]
    for number, finding in enumerate(findings, 1):
        lines += [
            f"### Finding {number}: {finding.sub_query}",
            "",
            f"- Round: {finding.round_num}",
            f"- Source count: {len(finding.sources)}",
            f"- Status: {'failed' if finding.error else 'ok'}",
            "",
            finding.summary.strip(),
            "",
        ]

    lines += ["## Sources", ""]
    for source in sources:
        lines += [f"### [{source['index']}] {source.get('title') or 'Untitled'}", ""]
        lines.append(f"- URL: {source.get('url', '')}")
        if source.get("snippet"):
            lines += ["", source["snippet"].strip()]
        lines.append("")

    lines += ["## Provenance", "", provenance.to_markdown().strip(), ""]
    path.write_text("\n".join(lines))
    return str(path)
