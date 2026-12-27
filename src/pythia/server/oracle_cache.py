"""Oracle AI Vector Search storage: answers worth reusing, search history and past research."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import NamedTuple

import oracledb

from pythia.embeddings import generate_embedding as _generate_embedding
from pythia.paths import schema_file
from pythia.server.llm_client import LLMClient
from pythia.server.question_match import compare

logger = logging.getLogger(__name__)

# Return LOBs as strings/bytes instead of AsyncLOB objects
oracledb.defaults.fetch_lobs = False

# How long a request may wait for the database before Pythia carries on without it.
_CONNECT_TIMEOUT_S = 3.0
_ACQUIRE_TIMEOUT_MS = 4000

# How many stored questions are checked before giving up on a cache hit.
_CANDIDATES = 3

# Columns that tables created by earlier releases may lack.
_ADDED_COLUMNS = {
    "pythia_cache": {"suggestions": "CLOB"},
    "pythia_research": {
        "slug": "VARCHAR2(100)",
        "parent_id": "RAW(16) REFERENCES pythia_research(id)",
        "verification_status": "VARCHAR2(50)",
        "verification_summary": "VARCHAR2(4000)",
        "provenance": "CLOB",
    },
}
# Indexes that earlier releases created but no query ever used.
_RETIRED_INDEXES = ("pythia_cache_vec_idx", "pythia_research_vec_idx", "pythia_findings_vec_idx")


@dataclass
class CacheEntry:
    query: str
    answer: str
    sources: list[dict]
    model_used: str
    similarity: float = 0.0
    hit_count: int = 0
    created_at: datetime | None = None
    suggestions: list[str] = field(default_factory=list)
    id: str = ""


_ENTRY_COLUMNS = "id, query, answer, sources, model_used, hit_count, created_at, suggestions"


def _entry(row: tuple) -> CacheEntry:
    """A row of ``_ENTRY_COLUMNS`` followed by the similarity."""
    return CacheEntry(
        id=row[0].hex(),
        query=row[1],
        answer=row[2],
        sources=json.loads(row[3]) if row[3] else [],
        model_used=row[4],
        hit_count=row[5],
        created_at=row[6],
        suggestions=json.loads(row[7]) if row[7] else [],
        similarity=float(row[8]),
    )


class NearMiss(NamedTuple):
    """The closest stored question, and why its answer was not reused."""

    query: str
    similarity: float
    reason: str
    id: str = ""


class CacheLookup(NamedTuple):
    """Result of a cache lookup. The embedding is returned so ``store`` can reuse it."""

    entry: CacheEntry | None
    embedding: str
    near_miss: NearMiss | None = None


def _iso(value: datetime | None) -> str | None:
    """Timestamps are stored in UTC without an offset; say so on the way out."""
    return f"{value.isoformat(timespec='seconds')}Z" if value else None


def _schema_statements() -> list[str]:
    sql = re.sub(r"--[^\n]*", "", schema_file().read_text())
    return [statement.strip() for statement in sql.split(";") if statement.strip()]


class OracleCache:
    """Everything Pythia remembers. Embeddings are generated in Python and stored as VECTOR."""

    def __init__(
        self,
        dsn: str,
        user: str,
        password: str,
        similarity_threshold: float = 0.75,
        verify: bool = True,
        judge: LLMClient | None = None,
    ):
        self.dsn = dsn
        self.user = user
        self.password = password
        self.similarity_threshold = similarity_threshold
        self.verify = verify
        self.judge = judge
        self._pool: oracledb.AsyncConnectionPool | None = None
        self._schema_ready = False
        self._schema_lock = asyncio.Lock()

    async def connect(self) -> None:
        """Create the connection pool. Never raises: Pythia answers questions without a database."""
        try:
            self._pool = oracledb.create_pool_async(
                user=self.user,
                password=self.password,
                dsn=self.dsn,
                min=0,
                max=4,
                getmode=oracledb.POOL_GETMODE_TIMEDWAIT,
                wait_timeout=_ACQUIRE_TIMEOUT_MS,
                tcp_connect_timeout=_CONNECT_TIMEOUT_S,
            )
        except Exception as e:
            logger.warning(f"Oracle connection pool creation failed: {e}")
            self._pool = None

    async def close(self) -> None:
        """Close connection pool."""
        if self._pool:
            await self._pool.close()

    @asynccontextmanager
    async def _session(self) -> AsyncIterator[tuple]:
        """Yield ``(connection, cursor)``, creating the schema the first time a database answers."""
        async with self._pool.acquire() as conn:
            if not self._schema_ready:
                async with self._schema_lock:
                    if not self._schema_ready:
                        await self._apply_schema(conn)
                        self._schema_ready = True
            with conn.cursor() as cur:
                yield conn, cur

    async def _apply_schema(self, conn) -> None:
        with conn.cursor() as cur:
            await cur.execute(
                "SELECT LOWER(table_name), LOWER(column_name) FROM user_tab_columns "
                "WHERE table_name LIKE 'PYTHIA\\_%' ESCAPE '\\'"
            )
            existing: dict[str, set[str]] = {}
            for table, column in await cur.fetchall():
                existing.setdefault(table, set()).add(column)
            for table, columns in _ADDED_COLUMNS.items():
                for column, definition in columns.items():
                    if table in existing and column not in existing[table]:
                        await cur.execute(f"ALTER TABLE {table} ADD ({column} {definition})")
            for index in _RETIRED_INDEXES:
                await cur.execute(f"DROP INDEX IF EXISTS {index}")
            for statement in _schema_statements():
                await cur.execute(statement)

    async def generate_embedding(self, text: str) -> str:
        """Generate embedding string, offloaded to a thread."""
        return await asyncio.to_thread(_generate_embedding, text)

    async def lookup(self, query: str) -> CacheLookup:
        """Find a stored answer to the same question, or report the closest near miss."""
        if not self._pool:
            return CacheLookup(None, "")

        query_embedding = await self.generate_embedding(query)
        sql = f"""
            SELECT {_ENTRY_COLUMNS},
                   1 - VECTOR_DISTANCE(query_embedding, TO_VECTOR(:1, 384), COSINE) AS similarity
            FROM pythia_cache
            ORDER BY similarity DESC
            FETCH FIRST :2 ROWS ONLY
        """
        async with self._session() as (_, cur):
            await cur.execute(sql, [query_embedding, _CANDIDATES])
            rows = [row for row in await cur.fetchall() if self._is_cache_hit(float(row[8]))]

        near_miss = None
        for row in rows:
            entry = _entry(row)
            if self.verify:
                verdict = await compare(query, entry.query, self.judge)
                if not verdict.same:
                    near_miss = near_miss or NearMiss(
                        entry.query, entry.similarity, verdict.reason, entry.id
                    )
                    continue
            return CacheLookup(entry, query_embedding)
        return CacheLookup(None, query_embedding, near_miss)

    async def get_entry(self, entry_id: str) -> CacheEntry | None:
        """One stored answer by id."""
        if not self._pool:
            return None
        async with self._session() as (_, cur):
            await cur.execute(
                f"SELECT {_ENTRY_COLUMNS}, 1 FROM pythia_cache WHERE id = :1",
                [bytes.fromhex(entry_id)],
            )
            row = await cur.fetchone()
            return _entry(row) if row else None

    async def count_hit(self, entry_id: str) -> None:
        """Note that an answer was reused."""
        if not self._pool:
            return
        async with self._session() as (conn, cur):
            await cur.execute(
                "UPDATE pythia_cache SET hit_count = hit_count + 1, "
                "last_hit_at = SYS_EXTRACT_UTC(SYSTIMESTAMP) WHERE id = :1",
                [bytes.fromhex(entry_id)],
            )
            await conn.commit()

    async def store(
        self,
        query: str,
        answer: str,
        sources: list[dict],
        model_used: str,
        query_embedding: str | None = None,
    ) -> str:
        """Remember an answer, replacing any earlier one to the same question. Returns its id."""
        if not self._pool:
            return ""

        if not query_embedding:
            query_embedding = await self.generate_embedding(query)

        sql = """
            INSERT INTO pythia_cache (query, query_embedding, answer, sources, model_used)
            VALUES (:1, TO_VECTOR(:2, 384), :3, :4, :5)
            RETURNING id INTO :6
        """
        async with self._session() as (conn, cur):
            await cur.execute("DELETE FROM pythia_cache WHERE LOWER(query) = LOWER(:1)", [query])
            entry_id = cur.var(oracledb.DB_TYPE_RAW)
            await cur.execute(
                sql,
                [query, query_embedding, answer, json.dumps(sources), model_used, entry_id],
            )
            await conn.commit()
            return entry_id.getvalue()[0].hex()

    async def attach_suggestions(self, entry_id: str, suggestions: list[str]) -> None:
        """Keep follow-up questions with an answer, so serving it again needs no LLM call."""
        if not self._pool or not entry_id:
            return
        async with self._session() as (conn, cur):
            await cur.execute(
                "UPDATE pythia_cache SET suggestions = :1 WHERE id = :2",
                [json.dumps(suggestions), bytes.fromhex(entry_id)],
            )
            await conn.commit()

    async def record_search(
        self, query: str, cache_hit: bool, response_time_ms: int, model_used: str
    ) -> None:
        """Record a search in history."""
        if not self._pool:
            return

        sql = """
            INSERT INTO pythia_history (query, cache_hit, response_time_ms, model_used)
            VALUES (:1, :2, :3, :4)
        """
        async with self._session() as (conn, cur):
            await cur.execute(sql, [query, 1 if cache_hit else 0, response_time_ms, model_used])
            await conn.commit()

    async def get_stats(self) -> dict:
        """Get search statistics."""
        names = (
            "total_searches",
            "cache_hits",
            "cache_hit_rate",
            "avg_response_ms",
            "active_days",
            "median_hit_ms",
            "median_miss_ms",
            "answers",
            "findings",
        )
        row = None
        if self._pool:
            async with self._session() as (_, cur):
                await cur.execute(f"SELECT {', '.join(names)} FROM pythia_stats")
                row = await cur.fetchone()
        return {
            name: value or 0 for name, value in zip(names, row or [0] * len(names), strict=True)
        }

    async def get_cache_size(self) -> int:
        """Get number of cached entries."""
        if not self._pool:
            return 0
        async with self._session() as (_, cur):
            await cur.execute("SELECT COUNT(*) FROM pythia_cache")
            row = await cur.fetchone()
            return row[0] if row else 0

    async def clear_cache(self) -> int:
        """Delete all cached entries. Returns count deleted."""
        if not self._pool:
            return 0
        async with self._session() as (conn, cur):
            await cur.execute("DELETE FROM pythia_cache")
            count = cur.rowcount
            await conn.commit()
            return count

    async def get_history(self, limit: int = 20) -> list[dict]:
        """Get recent search history."""
        if not self._pool:
            return []
        async with self._session() as (_, cur):
            await cur.execute(
                "SELECT query, cache_hit, response_time_ms, model_used, created_at "
                "FROM pythia_history ORDER BY created_at DESC FETCH FIRST :1 ROWS ONLY",
                [limit],
            )
            return [
                {
                    "query": r[0],
                    "cache_hit": bool(r[1]),
                    "response_time_ms": r[2],
                    "model_used": r[3],
                    "created_at": _iso(r[4]),
                }
                for r in await cur.fetchall()
            ]

    async def health(self) -> bool:
        """Check Oracle connectivity."""
        try:
            if not self._pool:
                return False
            async with self._session() as (_, cur):
                await cur.execute("SELECT 1 FROM DUAL")
                return True
        except Exception as exc:
            logger.debug("Oracle health check failed: %s", exc)
            return False

    async def recall_findings(
        self, query: str, threshold: float = 0.70, limit: int = 5
    ) -> list[dict]:
        """Recall related findings from past research sessions via vector similarity."""
        if not self._pool:
            return []
        query_embedding = await self.generate_embedding(query)
        sql = """
            SELECT f.sub_query, f.summary, f.sources, r.query, f.created_at, r.slug,
                   1 - VECTOR_DISTANCE(f.finding_embedding, TO_VECTOR(:1, 384), COSINE)
                       AS similarity
            FROM pythia_findings f
            JOIN pythia_research r ON f.research_id = r.id
            WHERE DBMS_LOB.GETLENGTH(f.sources) > 2
            ORDER BY similarity DESC
            FETCH FIRST :2 ROWS ONLY
        """
        async with self._session() as (_, cur):
            await cur.execute(sql, [query_embedding, limit])
            return [
                {
                    "sub_query": row[0],
                    "summary": row[1],
                    "sources": json.loads(row[2]) if row[2] else [],
                    "research_query": row[3],
                    "created_at": _iso(row[4]),
                    "slug": row[5],
                    "similarity": float(row[6]),
                }
                for row in await cur.fetchall()
                if float(row[6]) >= threshold
            ]

    async def store_research(
        self,
        query: str,
        report: str,
        sub_queries: list[str],
        rounds_used: int,
        total_sources: int,
        model_used: str,
        elapsed_ms: int,
        slug: str | None = None,
        parent_id: str | None = None,
        verification_status: str | None = None,
        verification_summary: str | None = None,
        provenance: str | None = None,
    ) -> str:
        """Store a research session. Returns the research ID."""
        if not self._pool:
            return ""
        query_embedding = await self.generate_embedding(query)
        sql = """
            INSERT INTO pythia_research (
                query, query_embedding, report, sub_queries,
                rounds_used, total_sources, model_used, elapsed_ms,
                slug, parent_id, verification_status, verification_summary, provenance
            ) VALUES (
                :1, TO_VECTOR(:2, 384), :3, :4,
                :5, :6, :7, :8,
                :9, :10, :11, :12, :13
            )
            RETURNING id INTO :14
        """
        async with self._session() as (conn, cur):
            research_id = cur.var(oracledb.DB_TYPE_RAW)
            await cur.execute(
                sql,
                [
                    query,
                    query_embedding,
                    report,
                    json.dumps(sub_queries),
                    rounds_used,
                    total_sources,
                    model_used,
                    elapsed_ms,
                    slug,
                    bytes.fromhex(parent_id) if parent_id else None,
                    verification_status,
                    (verification_summary or "")[:1000],
                    provenance,
                    research_id,
                ],
            )
            await conn.commit()
            return research_id.getvalue()[0].hex()

    async def store_findings_batch(self, research_id: str, findings: list[dict]) -> None:
        """Store findings in one transaction. Each needs: sub_query, summary, sources, round_num."""
        if not self._pool or not findings:
            return
        sql = """
            INSERT INTO pythia_findings (research_id, sub_query, finding_embedding, summary, sources, round_num)
            VALUES (:1, :2, TO_VECTOR(:3, 384), :4, :5, :6)
        """
        embeddings = await asyncio.gather(
            *(self.generate_embedding(f"{f['sub_query']} {f['summary'][:200]}") for f in findings)
        )
        rows = [
            [
                bytes.fromhex(research_id),
                f["sub_query"],
                embedding,
                f["summary"],
                json.dumps(f["sources"]),
                f["round_num"],
            ]
            for f, embedding in zip(findings, embeddings, strict=True)
        ]
        async with self._session() as (conn, cur):
            await cur.executemany(sql, rows)
            await conn.commit()

    async def list_research(self, limit: int = 50) -> list[dict]:
        """The latest version of every research session, newest first."""
        if not self._pool:
            return []
        sql = """
            SELECT slug, query, rounds_used, total_sources, verification_status, elapsed_ms,
                   model_used, created_at, versions
            FROM (
                SELECT r.*, COUNT(*) OVER (PARTITION BY slug) AS versions,
                       ROW_NUMBER() OVER (PARTITION BY slug ORDER BY created_at DESC) AS recency
                FROM pythia_research r
                WHERE slug IS NOT NULL
            )
            WHERE recency = 1
            ORDER BY created_at DESC
            FETCH FIRST :1 ROWS ONLY
        """
        async with self._session() as (_, cur):
            await cur.execute(sql, [limit])
            return [
                {
                    "slug": r[0],
                    "query": r[1],
                    "rounds_used": r[2],
                    "total_sources": r[3],
                    "verification_status": r[4],
                    "elapsed_ms": r[5],
                    "model_used": r[6],
                    "created_at": _iso(r[7]),
                    "versions": r[8],
                }
                for r in await cur.fetchall()
            ]

    async def get_research_by_slug(self, slug: str) -> dict | None:
        """Load a research session by slug. Returns the most recent match."""
        if not self._pool:
            return None
        sql = """
            SELECT id, query, report, sub_queries, rounds_used, total_sources,
                   model_used, elapsed_ms, slug, parent_id,
                   verification_status, verification_summary, provenance, created_at
            FROM pythia_research
            WHERE slug = :1
            ORDER BY created_at DESC
            FETCH FIRST 1 ROW ONLY
        """
        async with self._session() as (_, cur):
            await cur.execute(sql, [slug])
            row = await cur.fetchone()
            if not row:
                return None
            return {
                "id": row[0].hex() if row[0] else None,
                "query": row[1],
                "report": row[2],
                "sub_queries": json.loads(row[3]) if row[3] else [],
                "rounds_used": row[4],
                "total_sources": row[5],
                "model_used": row[6],
                "elapsed_ms": row[7],
                "slug": row[8],
                "parent_id": row[9].hex() if row[9] else None,
                "verification_status": row[10],
                "verification_summary": row[11],
                "provenance": row[12],
                "created_at": _iso(row[13]),
            }

    async def get_findings_for_research(self, research_id: str) -> list[dict]:
        """Load every finding a session's report builds on, including those of its ancestors."""
        if not self._pool:
            return []
        sql = """
            SELECT f.sub_query, f.summary, f.sources, f.round_num, f.created_at
            FROM pythia_findings f
            WHERE f.research_id IN (
                SELECT id FROM pythia_research START WITH id = :1 CONNECT BY PRIOR parent_id = id
            )
            ORDER BY f.created_at, f.round_num
        """
        async with self._session() as (_, cur):
            await cur.execute(sql, [bytes.fromhex(research_id)])
            return [
                {
                    "sub_query": row[0],
                    "summary": row[1],
                    "sources": json.loads(row[2]) if row[2] else [],
                    "round_num": row[3],
                    "created_at": _iso(row[4]),
                }
                for row in await cur.fetchall()
            ]

    async def delete_research(self, slug: str) -> int:
        """Forget every version of a research session. Returns how many were deleted."""
        if not self._pool:
            return 0
        async with self._session() as (conn, cur):
            await cur.execute(
                "DELETE FROM pythia_findings WHERE research_id IN "
                "(SELECT id FROM pythia_research WHERE slug = :1)",
                [slug],
            )
            await cur.execute("UPDATE pythia_research SET parent_id = NULL WHERE slug = :1", [slug])
            await cur.execute("DELETE FROM pythia_research WHERE slug = :1", [slug])
            deleted = cur.rowcount
            await conn.commit()
            return deleted

    async def memory_vectors(self, limit: int = 600) -> list[dict]:
        """The most recent remembered questions and findings, with their embeddings."""
        if not self._pool:
            return []
        sql = """
            SELECT kind, label, slug, created_at, embedding FROM (
                SELECT 'answer' AS kind, query AS label, NULL AS slug, created_at,
                       query_embedding AS embedding
                FROM pythia_cache
                UNION ALL
                SELECT 'finding', f.sub_query, r.slug, f.created_at, f.finding_embedding
                FROM pythia_findings f JOIN pythia_research r ON r.id = f.research_id
                WHERE DBMS_LOB.GETLENGTH(f.sources) > 2
            )
            ORDER BY created_at DESC
            FETCH FIRST :1 ROWS ONLY
        """
        async with self._session() as (_, cur):
            await cur.execute(sql, [limit])
            return [
                {
                    "kind": r[0],
                    "label": r[1],
                    "slug": r[2],
                    "created_at": _iso(r[3]),
                    "embedding": r[4],
                }
                for r in await cur.fetchall()
            ]

    def _is_cache_hit(self, similarity: float) -> bool:
        return similarity >= self.similarity_threshold
