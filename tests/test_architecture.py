"""Architecture checks for rules that used to live only in agent instructions.

Source, schema and config files are read statically: nothing here needs a database, a network
connection or a model download.
"""

from __future__ import annotations

import ast
import re
import tomllib
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel

from pythia import embeddings
from pythia.config import OracleConfig, PythiaConfig, SearxngConfig

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "pythia"
ORACLE_CACHE = SRC / "server" / "oracle_cache.py"


def _python_sources() -> list[Path]:
    return sorted(SRC.rglob("*.py"))


def _sql_text() -> str:
    """Every string literal in oracle_cache.py, which is the only module that talks SQL."""
    tree = ast.parse(ORACLE_CACHE.read_text())
    return "\n".join(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    )


def _split_top_level(body: str) -> list[str]:
    """Split a comma-separated SQL list, ignoring commas nested in parentheses."""
    items, depth, current = [], 0, []
    for char in body:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        if char == "," and depth == 0:
            items.append("".join(current))
            current = []
        else:
            current.append(char)
    items.append("".join(current))
    return [item.strip() for item in items if item.strip()]


def _balanced_body(text: str, start: int) -> str:
    """Return the text inside the parenthesis that opens at ``text[start]``."""
    depth = 0
    for end in range(start, len(text)):
        depth += {"(": 1, ")": -1}.get(text[end], 0)
        if depth == 0:
            return text[start + 1 : end]
    raise ValueError("unbalanced parenthesis in SQL")


def _schema_objects() -> dict[str, set[str]]:
    """Tables and views (lowercase) with their columns, from setup_schema.sql and migrations."""
    sql = "\n".join(
        path.read_text()
        for path in [ROOT / "setup_schema.sql", *sorted((ROOT / "migrations").glob("*.sql"))]
    )
    sql = re.sub(r"--[^\n]*", "", sql)
    objects: dict[str, set[str]] = {}
    for match in re.finditer(r"CREATE\s+TABLE\s+(\w+)\s*\(", sql, re.IGNORECASE):
        body = _balanced_body(sql, match.end() - 1)
        objects[match.group(1).lower()] = {
            item.split()[0].lower() for item in _split_top_level(body)
        }
    for match in re.finditer(r"ALTER\s+TABLE\s+(\w+)\s+ADD\s*\(", sql, re.IGNORECASE):
        body = _balanced_body(sql, match.end() - 1)
        objects[match.group(1).lower()] |= {
            item.split()[0].lower() for item in _split_top_level(body)
        }
    for match in re.finditer(
        r"CREATE\s+(?:OR\s+REPLACE\s+)?VIEW\s+(\w+)\s+AS\b", sql, re.IGNORECASE
    ):
        select = sql[match.end() :].split(";", 1)[0]
        objects[match.group(1).lower()] = {
            name.lower()
            for name in re.findall(r"\bAS\s+(\w+)\s*(?:,|\bFROM\b)", select, re.IGNORECASE)
        }
    return objects


def _imports(path: Path) -> Iterator[tuple[str, str | None]]:
    """Yield (module, imported name) for every absolute import in ``path``."""
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, None
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for alias in node.names:
                yield node.module, alias.name


def _unknown_keys(model: type[BaseModel], data: dict, prefix: str = "") -> list[str]:
    unknown = []
    for key, value in data.items():
        field = model.model_fields.get(key)
        if field is None:
            unknown.append(prefix + key)
        elif isinstance(value, dict) and isinstance(field.annotation, type):
            if issubclass(field.annotation, BaseModel):
                unknown += _unknown_keys(field.annotation, value, f"{prefix}{key}.")
    return unknown


# --- Embeddings -------------------------------------------------------------------------------


def test_embeddings_are_generated_in_python():
    """Vectors come from sentence-transformers and reach Oracle through TO_VECTOR(...)."""
    in_database = [
        str(path.relative_to(ROOT))
        for path in _python_sources()
        if "VECTOR_EMBEDDING" in path.read_text()
    ]
    assert not in_database, (
        f"Oracle's in-database VECTOR_EMBEDDING() must not be used: {in_database}"
    )
    assert "TO_VECTOR(" in _sql_text()
    assert ("pythia.embeddings", "generate_embedding") in set(_imports(ORACLE_CACHE))


def test_to_vector_dimension_matches_embedding_model():
    """Each TO_VECTOR(:bind, N) literal must equal the dimension the embedding model produces."""
    dimensions = {int(n) for n in re.findall(r"TO_VECTOR\(\s*:\w+\s*,\s*(\d+)\s*\)", _sql_text())}
    assert dimensions == {embeddings.DIMENSIONS}


# --- Oracle schema ----------------------------------------------------------------------------


def test_oracle_cache_sql_matches_the_schema():
    """Every table, view and INSERT column used by OracleCache exists in setup_schema.sql or a
    migration, so a code/schema mismatch surfaces here and not against a live database."""
    schema = _schema_objects()
    sql = _sql_text()

    referenced = {
        name.lower()
        for name in re.findall(r"\b(?:FROM|JOIN|INTO|UPDATE)\s+(pythia_\w+)", sql, re.IGNORECASE)
    }
    assert referenced, "no pythia_* tables found in the SQL; the pattern needs updating"
    assert referenced <= schema.keys(), f"not in the schema: {sorted(referenced - schema.keys())}"

    inserts = re.findall(r"INSERT\s+INTO\s+(\w+)\s*\(([^)]*)\)", sql, re.IGNORECASE)
    assert inserts
    for table, columns in inserts:
        written = {column.strip().lower() for column in columns.split(",")}
        missing = written - schema[table.lower()]
        assert not missing, f"{table} has no column(s) {sorted(missing)}"


# --- Scraper and dead-code policy -------------------------------------------------------------


def test_scraper_launches_no_browser():
    """Only scrapling's static Fetcher is used; browser fetchers and Playwright stay out of src."""
    for path in _python_sources():
        for module, name in _imports(path):
            root = module.split(".")[0]
            assert root not in {"playwright", "patchright"}, f"{path.name} imports {module}"
            if root == "scrapling":
                assert (module, name) == ("scrapling.fetchers", "Fetcher"), (
                    f"{path.name} imports {module}.{name}; browser fetchers are not allowed"
                )


_VULTURE_SUPPRESSION = re.compile(r"#\s*noqa(?!\s*:)|#\s*noqa\s*:[^\n]*\bV\d{3}\b|whitelist")


def test_dead_code_false_positives_are_configured_not_suppressed_inline():
    """vulture false positives belong in pyproject.toml ignore_names, never in source."""
    inline = [
        f"{path.relative_to(ROOT)}:{number}"
        for path in _python_sources()
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if _VULTURE_SUPPRESSION.search(line)
    ]
    assert not inline, f"inline dead-code suppressions: {inline}"
    vulture = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["vulture"]
    assert vulture["ignore_names"]


# --- Config and infrastructure ----------------------------------------------------------------


def test_default_service_ports_match_docker_compose():
    """Config defaults point at the host ports docker-compose.yml publishes."""
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]

    def published_port(service: str) -> int:
        return int(services[service]["ports"][0].split(":")[-2])

    assert published_port("oracle") == int(OracleConfig().dsn.split("/")[0].rsplit(":", 1)[1])
    assert published_port("searxng") == urlparse(SearxngConfig().base_url).port


def test_pythia_yaml_sets_only_known_config_keys():
    """pydantic ignores unknown keys silently, so a typo in pythia.yaml would go unnoticed."""
    data = yaml.safe_load((ROOT / "pythia.yaml").read_text())
    assert _unknown_keys(PythiaConfig, data) == []
    PythiaConfig(**data)
