-- Oracle AI Database 26ai schema for Pythia.
--
-- OracleCache applies this file on first connect, one statement at a time, so every statement has to
-- be safe to run again. The database user only needs DB_DEVELOPER_ROLE and tablespace quota;
-- docker/oracle/create-user.sh sets that up in the bundled container.
--
-- There are no vector indexes on purpose. A personal instance holds thousands of rows, where an exact
-- scan answers in a few milliseconds with perfect recall (see docs/architecture.md for timings).

-- Answers that can be served again for a question with the same meaning
CREATE TABLE IF NOT EXISTS pythia_cache (
    id              RAW(16) DEFAULT SYS_GUID() PRIMARY KEY,
    query           VARCHAR2(4000) NOT NULL,
    query_embedding VECTOR(384, FLOAT32) NOT NULL,
    answer          CLOB           NOT NULL,
    sources         CLOB           NOT NULL,
    suggestions     CLOB,
    model_used      VARCHAR2(100)  NOT NULL,
    created_at      TIMESTAMP      DEFAULT SYS_EXTRACT_UTC(SYSTIMESTAMP),
    hit_count       NUMBER         DEFAULT 0,
    last_hit_at     TIMESTAMP
);

-- One row per question asked
CREATE TABLE IF NOT EXISTS pythia_history (
    id               RAW(16) DEFAULT SYS_GUID() PRIMARY KEY,
    query            VARCHAR2(4000) NOT NULL,
    cache_hit        NUMBER(1)      DEFAULT 0,
    response_time_ms NUMBER         NOT NULL,
    model_used       VARCHAR2(100),
    created_at       TIMESTAMP      DEFAULT SYS_EXTRACT_UTC(SYSTIMESTAMP)
);

-- Research sessions. Continuing or refining one adds a row with the same slug and a parent.
CREATE TABLE IF NOT EXISTS pythia_research (
    id                    RAW(16) DEFAULT SYS_GUID() PRIMARY KEY,
    query                 VARCHAR2(4000) NOT NULL,
    query_embedding       VECTOR(384, FLOAT32) NOT NULL,
    report                CLOB,
    sub_queries           CLOB,
    rounds_used           NUMBER         DEFAULT 0,
    total_sources         NUMBER         DEFAULT 0,
    model_used            VARCHAR2(100)  NOT NULL,
    elapsed_ms            NUMBER,
    slug                  VARCHAR2(100),
    parent_id             RAW(16) REFERENCES pythia_research(id),
    verification_status   VARCHAR2(50),
    verification_summary  VARCHAR2(4000),
    provenance            CLOB,
    created_at            TIMESTAMP      DEFAULT SYS_EXTRACT_UTC(SYSTIMESTAMP)
);

CREATE INDEX IF NOT EXISTS pythia_research_slug_idx ON pythia_research (slug);
CREATE INDEX IF NOT EXISTS pythia_research_parent_idx ON pythia_research (parent_id);

-- What each session learned, recalled by later sessions on related topics
CREATE TABLE IF NOT EXISTS pythia_findings (
    id                RAW(16) DEFAULT SYS_GUID() PRIMARY KEY,
    research_id       RAW(16)        NOT NULL REFERENCES pythia_research(id),
    sub_query         VARCHAR2(4000) NOT NULL,
    finding_embedding VECTOR(384, FLOAT32) NOT NULL,
    summary           CLOB           NOT NULL,
    sources           CLOB,
    round_num         NUMBER         DEFAULT 1,
    created_at        TIMESTAMP      DEFAULT SYS_EXTRACT_UTC(SYSTIMESTAMP)
);

CREATE INDEX IF NOT EXISTS pythia_findings_research_idx ON pythia_findings (research_id);

CREATE OR REPLACE VIEW pythia_stats AS
SELECT
    COUNT(*)                                             AS total_searches,
    SUM(cache_hit)                                       AS cache_hits,
    ROUND(SUM(cache_hit) / NULLIF(COUNT(*), 0) * 100, 1) AS cache_hit_rate,
    ROUND(AVG(response_time_ms), 0)                      AS avg_response_ms,
    ROUND(MEDIAN(CASE WHEN cache_hit = 1 THEN response_time_ms END), 0) AS median_hit_ms,
    ROUND(MEDIAN(CASE WHEN cache_hit = 0 AND query NOT LIKE '[research] %'
                      THEN response_time_ms END), 0)     AS median_miss_ms,
    COUNT(DISTINCT TRUNC(created_at))                    AS active_days,
    MAX((SELECT COUNT(*) FROM pythia_cache))             AS answers,
    -- Searches that found nothing are kept with their session but are not knowledge: '[]'
    MAX((SELECT COUNT(*) FROM pythia_findings
         WHERE DBMS_LOB.GETLENGTH(sources) > 2))         AS findings
FROM pythia_history;
