"""Deep research: plan, search, read, look for gaps, write a cited report, then check it.

Three entry points share one pipeline: ``research`` starts from a question, ``continue_research``
looks for what an earlier session missed, and ``refine_research`` digs into one aspect of it. Source
numbers keep counting across all three, so a citation means the same thing in every version.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from pythia.config import ResearchConfig
from pythia.provenance import ProvenanceRecord
from pythia.scraper import scrape_urls, select_passages
from pythia.server import research_prompts as prompts
from pythia.server.grounding import cited_indices, verify_grounding
from pythia.server.llm_client import LLMClient
from pythia.server.ollama import today_line
from pythia.server.oracle_cache import OracleCache
from pythia.server.research_report import evolution_lines, write_corpus
from pythia.server.searxng import SearxngClient, SearchResult
from pythia.skills import SkillDef, SkillLoader
from pythia.verification import VerificationResult, review_report
from pythia.workspace import ResearchLog, generate_slug

logger = logging.getLogger(__name__)

_MAX_SYNTHESIS_CHARS = 40000
_SUMMARY_CONTEXT_CHARS = (12000, 6000)  # first attempt, retry
_PAGES_PER_QUESTION = 3
_CHARS_PER_PAGE = 3500
_PARALLEL_REQUESTS = 3


class ResearchEventType(StrEnum):
    STATUS = "status"
    PLAN = "plan"
    ROUND_START = "round_start"
    FINDING = "finding"
    GAP_ANALYSIS = "gap_analysis"
    RECALL = "recall"
    EVOLUTION = "evolution"
    DRAFT_START = "draft_start"
    TOKEN = "token"
    VERIFY = "verify"
    COMPLETENESS_CHECK = "completeness_check"
    GROUNDING = "grounding"
    REPORT = "report"
    DONE = "done"


@dataclass
class ResearchEvent:
    event_type: ResearchEventType
    data: dict


@dataclass
class Finding:
    sub_query: str
    summary: str
    sources: list[dict] = field(default_factory=list)
    round_num: int = 1
    error: str | None = None


@dataclass
class _Run:
    """Everything one session accumulates."""

    kind: str  # research, continuation or refinement
    query: str
    slug: str
    model: str
    max_rounds: int
    max_sub_queries: int
    scrape: bool
    guidance: str = ""
    directive: str | None = None
    parent: dict | None = None
    prior_findings: list[Finding] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    seen_urls: set[str] = field(default_factory=set)
    recalled: list[dict] = field(default_factory=list)
    evolution: dict = field(default_factory=lambda: {"changes": [], "degraded": False})
    rounds_used: int = 0
    report: str = ""
    started: float = field(default_factory=time.monotonic)

    @property
    def all_findings(self) -> list[Finding]:
        return self.prior_findings + self.findings

    @property
    def next_index(self) -> int:
        return max((s["index"] for s in self.sources), default=0) + 1


def public_source(source: dict) -> dict:
    """A source without the page text kept for fact-checking."""
    return {k: v for k, v in source.items() if k != "evidence"}


def normalize_citations(text: str) -> str:
    """Models sometimes write [N3] or [Source 3] when told to cite as [N]."""
    return re.sub(r"\[(?:N|Source\s+)(\d+)\]", r"[\1]", text)


def _status(message: str) -> ResearchEvent:
    return ResearchEvent(ResearchEventType.STATUS, {"message": message})


def _plain(text: str) -> str:
    """Without the *emphasis* a model adds even where it is shown and searched for as typed."""
    return re.sub(r"(?<!\w)(\*\*|\*|`)(\S(?:[^*`]*\S)?)\1(?!\w)", r"\2", text).strip()


def _strings(value: object, limit: int) -> list[str]:
    """Coerce a model's list of questions to clean strings."""
    if not isinstance(value, list):
        return []
    return [_plain(item) for item in value if isinstance(item, str) and item.strip()][:limit]


class ResearchFailed(RuntimeError):
    """A run that cannot end in a report. The message is for the reader."""


class ResearchAgent:
    """Autonomous deep research agent with verification and provenance tracking."""

    def __init__(
        self,
        ollama: LLMClient,
        cache: OracleCache,
        searxng: SearxngClient,
        config: ResearchConfig,
        skills_dir: Path | str | None = None,
        workspace_dir: Path | str | None = None,
    ):
        self.ollama = ollama
        self.cache = cache
        self.searxng = searxng
        self.config = config
        self.skills = SkillLoader(skills_dir)
        self.log = ResearchLog(workspace_dir)

    # --- Entry points ---------------------------------------------------------------------------

    async def research(
        self,
        query: str,
        model_override: str | None = None,
        skill_override: str | None = None,
    ) -> AsyncIterator[ResearchEvent]:
        """Run autonomous deep research on a query. Yields events as they occur."""
        skill = self.skills.get(skill_override) if skill_override else self.skills.match(query)
        run = self._new_run("research", query, await self._free_slug(query), model_override, skill)

        yield _status("Searching knowledge base for related research...")
        run.recalled = await self._recall(query)
        if run.recalled:
            yield ResearchEvent(
                ResearchEventType.RECALL,
                {
                    "count": len(run.recalled),
                    "findings": [
                        {
                            "sub_query": r["sub_query"],
                            "similarity": round(r["similarity"], 2),
                            "from_query": r["research_query"],
                            "slug": r.get("slug"),
                            "created_at": r.get("created_at"),
                        }
                        for r in run.recalled
                    ],
                },
            )

        yield _status("Planning research strategy...")
        plan = await self._plan(
            prompts.DECOMPOSE_SYSTEM,
            prompts.DECOMPOSE_USER.format(query=query),
            run,
            fallback=[query, f"What is {query}", f"{query} latest developments"],
        )
        yield self._plan_event(run, plan, skill)
        self.log.append(run.slug, "Research started", f"Query: {query}")

        async for event in self._investigate(run, plan, gap_question=query):
            yield event

        run.evolution = await self._analyze_evolution(run)
        if run.evolution["changes"]:
            yield ResearchEvent(ResearchEventType.EVOLUTION, run.evolution)

        async for event in self._write_until_complete(run):
            yield event
        async for event in self._finish(run):
            yield event

    async def continue_research(
        self,
        slug: str,
        focus: str | None = None,
        model_override: str | None = None,
    ) -> AsyncIterator[ResearchEvent]:
        """Continue a prior investigation by slug, running additional rounds to fill gaps."""
        yield _status(f"Loading prior investigation '{slug}'...")
        run = await self._resume("continuation", slug, model_override, focus)
        if run is None:
            yield self._not_found(slug)
            return
        yield _status(f"Loaded {len(run.prior_findings)} prior findings. Planning continuation...")

        plan = await self._plan(
            prompts.CONTINUE_DECOMPOSE_SYSTEM,
            prompts.CONTINUE_DECOMPOSE_USER.format(
                query=run.query,
                focus_section=f"Focus area for continuation: {focus}" if focus else "",
                prior_findings_text=self._findings_text(run.prior_findings),
            ),
            run,
            fallback=[f"{run.query} latest developments", f"{run.query} in depth"],
        )
        yield self._plan_event(run, plan)

        async for event in self._investigate(run, plan, gap_question=run.query):
            yield event
        yield _status("Synthesizing updated report...")
        async for event in self._write_draft(run, *self._synthesis_prompt(run)):
            yield event
        async for event in self._finish(run):
            yield event

    async def refine_research(
        self,
        slug: str,
        directive: str,
        model_override: str | None = None,
    ) -> AsyncIterator[ResearchEvent]:
        """Refine a prior investigation with a user-directed focus area."""
        yield _status(f"Loading investigation '{slug}' for refinement...")
        run = await self._resume("refinement", slug, model_override, directive)
        if run is None:
            yield self._not_found(slug)
            return
        yield _status(f"Loaded prior report. Generating focused queries for: {directive[:100]}")

        plan = await self._plan(
            prompts.REFINE_DECOMPOSE_SYSTEM,
            prompts.REFINE_DECOMPOSE_USER.format(
                query=run.query,
                directive=directive,
                report_preview=(run.parent.get("report") or "")[:2000],
            ),
            run,
            fallback=[directive, f"{run.query} {directive}"],
        )
        yield self._plan_event(run, plan)

        gap_question = f"{run.query} — focusing on: {directive}"
        async for event in self._investigate(run, plan, gap_question=gap_question):
            yield event
        yield _status("Synthesizing refined report...")
        user = prompts.REFINE_REPORT_USER.format(
            query=run.query,
            directive=directive,
            prior_report=run.parent.get("report") or "",
            new_findings_text=self._findings_text(run.findings),
            new_sources_text=self._sources_text(run.sources, run.findings),
        )
        async for event in self._write_draft(run, prompts.REFINE_REPORT_SYSTEM, user):
            yield event
        async for event in self._finish(run):
            yield event

    # --- Setting up a run -----------------------------------------------------------------------

    def _new_run(
        self,
        kind: str,
        query: str,
        slug: str,
        model_override: str | None,
        skill: SkillDef | None = None,
    ) -> _Run:
        run = _Run(
            kind=kind,
            query=query,
            slug=slug,
            model=model_override or self.ollama.model,
            max_rounds=self.config.max_rounds,
            max_sub_queries=self.config.max_sub_queries,
            scrape=self.config.deep_scrape,
        )
        if skill:
            logger.info("Using skill: %s", skill.name)
            run.max_rounds = skill.max_rounds or run.max_rounds
            run.max_sub_queries = skill.max_sub_queries or run.max_sub_queries
            run.scrape = skill.requires_scrape
            run.guidance = skill.user_prompt_template.replace("{query}", query).strip()
        return run

    async def _free_slug(self, query: str) -> str:
        """Slugs keep five words, so two questions can collide. Tell them apart by a short hash."""
        slug = generate_slug(query)
        try:
            existing = await self.cache.get_research_by_slug(slug)
        except Exception as exc:
            logger.warning("Could not check for an existing session: %s", exc)
            return slug
        if existing and existing["query"] != query:
            return f"{slug}-{hashlib.sha256(query.encode()).hexdigest()[:4]}"
        return slug

    async def _resume(
        self, kind: str, slug: str, model_override: str | None, directive: str | None
    ) -> _Run | None:
        """Build a run on top of a stored session, or None when there is no such session."""
        parent = await self.cache.get_research_by_slug(slug)
        if not parent:
            return None
        run = self._new_run(kind, parent["query"], slug, model_override)
        run.parent = parent
        run.directive = directive
        for stored in await self.cache.get_findings_for_research(parent["id"]):
            run.prior_findings.append(
                Finding(
                    stored["sub_query"], stored["summary"], stored["sources"], stored["round_num"]
                )
            )
            run.sources.extend(stored["sources"])
        run.seen_urls = {s["url"] for s in run.sources if s.get("url")}
        return run

    def _not_found(self, slug: str) -> ResearchEvent:
        return ResearchEvent(
            ResearchEventType.DONE,
            {
                "error": f"No investigation found with slug '{slug}'",
                "rounds_used": 0,
                "total_findings": 0,
                "total_sources": 0,
                "recalled_findings": 0,
                "elapsed_ms": 0,
                "slug": slug,
                "verification_status": "fail",
                "provenance": {},
            },
        )

    async def _recall(self, query: str) -> list[dict]:
        try:
            return await self.cache.recall_findings(
                query, threshold=self.config.recall_threshold, limit=5
            )
        except Exception as e:
            logger.warning("Recall failed, researching without past findings: %s", e)
            return []

    # --- Asking the model -----------------------------------------------------------------------

    async def _ask_json(self, system: str, user: str, model: str) -> dict:
        """Ask for a JSON object. Raises ValueError when the reply is anything else."""
        data = json.loads(await self.ollama.generate(system, user, json_mode=True, model=model))
        if not isinstance(data, dict):
            raise ValueError(f"expected a JSON object, got {type(data).__name__}")
        return data

    async def _plan(self, system: str, user: str, run: _Run, fallback: list[str]) -> list[str]:
        system = system.format(max_sub_queries=run.max_sub_queries)
        try:
            data = await self._ask_json(f"{system}\n\n{today_line()}", user, run.model)
            questions = _strings(data.get("sub_queries"), run.max_sub_queries)
        except ValueError as e:
            logger.warning("Failed to parse the research plan: %s", e)
            questions = []
        return questions or fallback[: run.max_sub_queries]

    def _plan_event(
        self, run: _Run, plan: list[str], skill: SkillDef | None = None
    ) -> ResearchEvent:
        return ResearchEvent(
            ResearchEventType.PLAN,
            {"sub_queries": plan, "slug": run.slug, "skill": skill.name if skill else None},
        )

    async def _analyze_gaps(
        self,
        query: str,
        findings: list[Finding],
        model: str,
        max_follow_ups: int | None = None,
    ) -> dict:
        """Use LLM to identify gaps in current research findings."""
        limit = max_follow_ups or self.config.max_sub_queries
        try:
            data = await self._ask_json(
                prompts.GAP_ANALYSIS_SYSTEM.format(max_follow_ups=limit),
                prompts.GAP_ANALYSIS_USER.format(
                    query=query, findings_text=self._findings_text(findings)[:_MAX_SYNTHESIS_CHARS]
                ),
                model,
            )
            return {
                "sufficient": bool(data.get("sufficient", False)),
                "gaps": _strings(data.get("gaps"), limit),
                "reasoning": _plain(str(data.get("reasoning", ""))),
                "degraded": False,
            }
        except Exception as e:
            logger.warning("Gap analysis failed: %s", e)
            return {
                "sufficient": False,
                "gaps": [],
                "reasoning": "Gap analysis failed; treating completeness as unknown.",
                "degraded": True,
                "error": type(e).__name__,
            }

    async def _verify_completeness(
        self,
        query: str,
        report: str,
        model: str,
        max_follow_ups: int | None = None,
    ) -> dict:
        """Post-synthesis completeness verification. Returns status, reasoning, follow_up_queries."""
        limit = max_follow_ups or self.config.max_sub_queries
        try:
            data = await self._ask_json(
                prompts.COMPLETENESS_SYSTEM.format(max_follow_ups=limit),
                prompts.COMPLETENESS_USER.format(query=query, report=report),
                model,
            )
            status = data.get("status")
            return {
                "status": status if status in {"COMPLETE", "INCOMPLETE", "STUCK"} else "STUCK",
                "reasoning": _plain(str(data.get("reasoning", ""))),
                "follow_up_queries": _strings(data.get("follow_up_queries"), limit),
                "degraded": False,
            }
        except Exception as e:
            logger.warning("Completeness verification failed: %s", e)
            return {
                "status": "STUCK",
                "reasoning": "Completeness verification failed; treating status as unknown.",
                "follow_up_queries": [],
                "degraded": True,
                "error": type(e).__name__,
            }

    async def _analyze_evolution(self, run: _Run, max_changes: int = 5) -> dict:
        """Compare recalled past findings against the new ones.

        Returns ``{"changes": [...], "degraded": bool}`` where each change has ``type`` in
        (contradiction, update, confirmation).
        """
        if not self.config.evolution_check or not run.recalled or not run.findings:
            return {"changes": [], "degraded": False}

        past = "\n\n".join(
            f'- From "{r.get("research_query", "?")}" (similarity {r.get("similarity", 0):.2f}): '
            f"{r.get('summary', '')[:400]}"
            for r in run.recalled[:5]
        )
        new = "\n\n".join(f"- {f.sub_query}: {f.summary[:400]}" for f in run.findings[:12])
        try:
            data = await self._ask_json(
                prompts.EVOLUTION_SYSTEM,
                prompts.EVOLUTION_USER.format(
                    query=run.query, past_findings=past, new_findings=new
                ),
                run.model,
            )
            changes = data.get("changes", [])
            if not isinstance(changes, list):
                raise ValueError("changes is not a list")
        except Exception as e:  # best-effort analysis; never fail research on LLM errors
            logger.warning("Evolution analysis failed: %s", e)
            return {"changes": [], "degraded": True, "error": type(e).__name__}
        valid = [
            c
            for c in changes
            if isinstance(c, dict) and c.get("type") in {"contradiction", "update", "confirmation"}
        ]
        return {"changes": valid[:max_changes], "degraded": False}

    # --- Searching and reading ------------------------------------------------------------------

    async def _investigate(
        self, run: _Run, questions: list[str], gap_question: str
    ) -> AsyncIterator[ResearchEvent]:
        """Run rounds of searching until the model sees no gaps or the round limit is reached."""
        for round_num in range(1, run.max_rounds + 1):
            sources_before = len(run.sources)
            async for event in self._round(run, questions, run.max_rounds):
                yield event
            found_nothing = len(run.sources) == sources_before
            if found_nothing and round_num == 1:
                refusing = ", ".join(self.searxng.unresponsive)
                raise ResearchFailed(
                    "The searches found nothing new to read."
                    + (f" Refusing or not responding: {refusing}." if refusing else "")
                )
            if found_nothing or round_num == run.max_rounds:
                return

            yield _status(f"Analyzing research completeness (round {round_num})...")
            gaps = await self._analyze_gaps(
                gap_question, run.all_findings, run.model, max_follow_ups=run.max_sub_queries
            )
            yield ResearchEvent(ResearchEventType.GAP_ANALYSIS, gaps)
            if gaps["sufficient"] or not gaps["gaps"]:
                return
            questions = gaps["gaps"]
            self.log.append(
                run.slug, f"Round {round_num} complete", f"Gaps: {', '.join(questions[:3])}"
            )

    async def _round(
        self, run: _Run, questions: list[str], max_rounds: int
    ) -> AsyncIterator[ResearchEvent]:
        """Search and read for every question at once, yielding each finding as it lands."""
        run.rounds_used += 1
        round_num = run.rounds_used
        yield ResearchEvent(
            ResearchEventType.ROUND_START,
            {
                "round": round_num,
                "max_rounds": max_rounds,
                "num_queries": len(questions),
                "questions": questions,
            },
        )
        semaphore = asyncio.Semaphore(_PARALLEL_REQUESTS)

        async def search(question: str) -> list[SearchResult]:
            async with semaphore:
                try:
                    return await self.searxng.search(question)
                except Exception as e:
                    logger.warning("Search failed for %r: %s", question, e)
                    return []

        # Numbers are handed out only once every search is back, so they do not depend on timing.
        findings: list[Finding] = []
        reading = []
        for question, results in zip(
            questions, await asyncio.gather(*map(search, questions)), strict=True
        ):
            sources = self._new_sources(run, results)
            if sources:
                reading.append(self._read_and_summarize(run, question, sources, semaphore))
                continue
            if results:
                summary = "No new sources found; all search results were already used."
            elif refusing := self.searxng.unresponsive:
                summary = f"Nothing found. Search engines refusing: {', '.join(refusing)}."
            else:
                summary = "Nothing found."
            finding = Finding(question, summary, round_num=round_num)
            findings.append(finding)
            yield self._finding_event(finding)

        for task in asyncio.as_completed(reading):
            finding = await task
            finding.round_num = round_num
            findings.append(finding)
            yield self._finding_event(finding)

        order = {question: i for i, question in enumerate(questions)}
        run.findings.extend(sorted(findings, key=lambda f: order[f.sub_query]))

    def _new_sources(self, run: _Run, results: list[SearchResult]) -> list[dict]:
        """Number the results that no earlier question already brought up."""
        added = []
        for r in results:
            if r.url in run.seen_urls:
                continue
            run.seen_urls.add(r.url)
            source = {
                "index": run.next_index,
                "title": r.title,
                "url": r.url,
                "snippet": r.snippet,
            }
            run.sources.append(source)
            added.append(source)
        return added

    async def _read_and_summarize(
        self, run: _Run, question: str, sources: list[dict], semaphore: asyncio.Semaphore
    ) -> Finding:
        async with semaphore:
            if run.scrape:
                pages = await scrape_urls(
                    [(s["url"], s["snippet"]) for s in sources[:_PAGES_PER_QUESTION]]
                )
                texts = {p.url: p.content for p in pages if p.success}
                for source in sources:
                    if text := texts.get(source["url"]):
                        source["evidence"] = select_passages(text, question, _CHARS_PER_PAGE)

            context = "\n\n".join(
                f"[{s['index']}] {s['title']}\nURL: {s['url']}\n{s.get('evidence', s['snippet'])}"
                for s in sources
            )
            summary, error = await self._summarize(question, context, len(sources), run.model)
        return Finding(question, summary, sources, error=error)

    async def _summarize(
        self, question: str, context: str, result_count: int, model: str
    ) -> tuple[str, str | None]:
        error = ""
        for limit in _SUMMARY_CONTEXT_CHARS:
            clipped = context[:limit]
            if len(context) > limit:
                clipped += "\n\n[Search context truncated for summarization.]"
            user = prompts.SUMMARIZE_USER.format(sub_query=question, context=clipped)
            try:
                summary = await self.ollama.generate(prompts.SUMMARIZE_SYSTEM, user, model=model)
                return normalize_citations(summary), None
            except Exception as e:
                error = type(e).__name__
                logger.warning("Summarizing %r from %s chars failed: %s", question, limit, e)
        return (
            f"Search returned {result_count} results but summarization failed after retry.",
            error,
        )

    def _finding_event(self, finding: Finding) -> ResearchEvent:
        return ResearchEvent(
            ResearchEventType.FINDING,
            {
                "sub_query": finding.sub_query,
                "summary": finding.summary,
                "summary_preview": finding.summary[:200],
                "sources": [public_source(s) for s in finding.sources],
                "num_sources": len(finding.sources),
                "round": finding.round_num,
                "summary_failed": finding.error is not None,
                "error": finding.error,
            },
        )

    # --- Writing and checking -------------------------------------------------------------------

    async def _write_until_complete(self, run: _Run) -> AsyncIterator[ResearchEvent]:
        """Write the report, and research further while it leaves the question partly open."""
        checks = self.config.max_completeness_checks
        for attempt in range(1, checks + 2):
            yield _status("Synthesizing research report...")
            async for event in self._write_draft(run, *self._synthesis_prompt(run)):
                yield event
            if attempt > checks:
                return

            yield _status(f"Verifying report completeness (check {attempt}/{checks})...")
            verdict = await self._verify_completeness(
                run.query, run.report, run.model, max_follow_ups=run.max_sub_queries
            )
            yield ResearchEvent(
                ResearchEventType.COMPLETENESS_CHECK,
                {"attempt": attempt, "max_attempts": checks, **verdict},
            )
            follow_ups = verdict["follow_up_queries"]
            if verdict["status"] != "INCOMPLETE" or not follow_ups:
                return
            yield _status(f"Report incomplete, running {len(follow_ups)} follow-up queries...")
            async for event in self._round(run, follow_ups, run.max_rounds + checks):
                yield event

    def _synthesis_prompt(self, run: _Run) -> tuple[str, str]:
        background = ""
        if run.recalled:
            background = "Related findings from past research sessions:\n" + "\n".join(
                f'- From "{r["research_query"]}" (similarity {r["similarity"]:.2f}): '
                f"{r['summary'][:300]}"
                for r in run.recalled
            )
        if run.evolution["changes"]:
            background += "\n\nHow this topic changed since your past research:\n" + "\n".join(
                evolution_lines(run.evolution["changes"])
            )
        findings = run.all_findings
        user = prompts.REPORT_USER.format(
            query=run.query,
            guidance=run.guidance,
            recall_section=background,
            num_rounds=max((f.round_num for f in findings), default=1),
            findings_text=self._findings_text(findings),
            sources_text=self._sources_text(run.sources, findings),
        )
        return prompts.REPORT_SYSTEM, user

    async def _write_draft(self, run: _Run, system: str, user: str) -> AsyncIterator[ResearchEvent]:
        if len(user) > _MAX_SYNTHESIS_CHARS:
            logger.warning("Synthesis prompt of %s chars truncated", len(user))
            user = user[:_MAX_SYNTHESIS_CHARS] + "\n\n[Content truncated for context length.]"
        yield ResearchEvent(ResearchEventType.DRAFT_START, {})
        parts = []
        stream = self.ollama.generate_stream(f"{system}\n\n{today_line()}", user, model=run.model)
        async for token in stream:
            parts.append(token)
            yield ResearchEvent(ResearchEventType.TOKEN, {"content": token})
        run.report = normalize_citations("".join(parts))

    async def _finish(self, run: _Run) -> AsyncIterator[ResearchEvent]:
        """Check the report, store it, and announce the final version."""
        yield _status("Verifying research output...")
        draft = run.report
        reviewed, verification = await review_report(
            self.ollama, run.report, run.sources, run.model
        )
        run.report = reviewed
        self._weigh_coverage(run, verification)
        yield ResearchEvent(
            ResearchEventType.VERIFY,
            {
                "status": verification.status,
                "claims_checked": verification.claims_checked,
                "issues_found": len(verification.issues),
                "issues": verification.issues,
                "summary": verification.summary,
            },
        )

        grounding = verify_grounding(
            run.report,
            run.sources,
            {s["index"]: s["evidence"] for s in run.sources if "evidence" in s},
        )
        yield ResearchEvent(ResearchEventType.GROUNDING, grounding.to_event())
        # The checks above may have rewritten what was streamed, so send the version that counts.
        yield ResearchEvent(
            ResearchEventType.REPORT,
            {"content": run.report, "revised": run.report.strip() != draft.strip()},
        )

        elapsed_ms = int((time.monotonic() - run.started) * 1000)
        cited = set(cited_indices(run.report))
        provenance = ProvenanceRecord(
            topic=run.query,
            slug=run.slug,
            rounds=run.rounds_used + ((run.parent or {}).get("rounds_used") or 0),
            sources_consulted=len(run.sources),
            sources_accepted=sum(s["index"] in cited for s in run.sources),
            sources_rejected=sum(s["index"] not in cited for s in run.sources),
            verification_status=verification.status,
            verification_summary=verification.summary,
            model_used=run.model,
            elapsed_ms=elapsed_ms,
        )
        corpus_path = write_corpus(
            self.log.directory / run.slug,
            query=run.query,
            report=run.report,
            findings=run.all_findings,
            sources=run.sources,
            provenance=provenance,
            kind=run.kind,
            directive=run.directive,
            evolution=run.evolution,
        )
        provenance.research_files = [corpus_path]
        stored = await self._store(run, provenance)
        self.log.append(
            run.slug,
            f"{run.kind.capitalize()} complete",
            f"{len(run.report)} chars, {len(run.findings)} findings, {len(run.sources)} sources. "
            f"Verification: {verification.status}",
        )

        data = {
            "rounds_used": run.rounds_used,
            "total_findings": len(run.findings),
            "total_sources": len(run.sources),
            "cited_sources": provenance.sources_accepted,
            "recalled_findings": len(run.recalled),
            "elapsed_ms": elapsed_ms,
            "slug": run.slug,
            "stored": stored,
            "model": run.model,
            "verification_status": verification.status,
            "provenance": provenance.to_dict(),
            "corpus_path": corpus_path,
            "failed_findings": sum(1 for f in run.findings if f.error),
            "evolution_changes": len(run.evolution["changes"]),
            "evolution_degraded": run.evolution["degraded"],
        }
        if run.kind == "continuation":
            data |= {"continued_from": run.slug, "prior_findings_loaded": len(run.prior_findings)}
        elif run.kind == "refinement":
            data |= {"refined_from": run.slug, "directive": run.directive}
        yield ResearchEvent(ResearchEventType.DONE, data)

    def _weigh_coverage(self, run: _Run, verification: VerificationResult) -> None:
        """Mark a report down when most of its questions went unanswered.

        Every sentence can match its source in a report that rests on two pages out of ten searches.
        """
        found = sum(bool(f.sources) for f in run.findings)
        if found > len(run.findings) / 2:
            return
        verification.status = "thin"
        refusing = self.searxng.unresponsive
        reason = f" Search engines refusing: {', '.join(refusing)}." if refusing else ""
        verification.summary = (
            f"Only {found} of {len(run.findings)} questions turned up new sources, so important "
            f"parts may be missing.{reason} {verification.summary}"
        )

    async def _store(self, run: _Run, provenance: ProvenanceRecord) -> bool:
        """Save the session. Returns whether it worked."""
        try:
            research_id = await self.cache.store_research(
                query=run.query,
                report=run.report,
                sub_queries=list(dict.fromkeys(f.sub_query for f in run.findings)),
                rounds_used=provenance.rounds,
                total_sources=len(run.sources),
                model_used=run.model,
                elapsed_ms=provenance.elapsed_ms,
                slug=run.slug,
                parent_id=run.parent["id"] if run.parent else None,
                provenance=provenance.to_markdown(),
                verification_status=provenance.verification_status,
                verification_summary=provenance.verification_summary,
            )
            if not research_id:
                return False
            if run.findings:
                await self.cache.store_findings_batch(
                    research_id=research_id,
                    findings=[
                        {
                            "sub_query": f.sub_query,
                            "summary": f.summary,
                            "sources": f.sources,
                            "round_num": f.round_num,
                        }
                        for f in run.findings
                    ],
                )
            await self.cache.record_search(
                query=f"[research] {run.query}",
                cache_hit=False,
                response_time_ms=provenance.elapsed_ms,
                model_used=run.model,
            )
        except Exception as e:
            logger.warning("Failed to store research results: %s", e)
            return False
        return True

    # --- Prompt fragments -----------------------------------------------------------------------

    def _findings_text(self, findings: list[Finding]) -> str:
        return "\n\n".join(
            f"### {f.sub_query} (Round {f.round_num})\n{f.summary}" for f in findings
        )

    def _sources_text(self, sources: list[dict], findings: list[Finding]) -> str:
        """Titles of the sources the findings cite. The findings already carry what they say."""
        cited = {index for f in findings for index in cited_indices(f.summary)}
        return "\n".join(
            f"[{s['index']}] {s.get('title') or 'Untitled'} — {s.get('url', 'no URL')}"
            for s in sources
            if s["index"] in cited
        )
