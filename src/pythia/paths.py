"""Filesystem paths: resources shipped inside the package, and the checkout around it."""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
RESOURCES = PACKAGE_ROOT / "resources"
WEB_ROOT = PACKAGE_ROOT / "web"


def skills_dir() -> Path:
    """Return the directory holding the bundled research skills."""
    return RESOURCES / "skills"


def schema_file() -> Path:
    """Return the Oracle DDL that ``OracleCache`` applies on first connect."""
    return RESOURCES / "schema.sql"


def docker_compose_file() -> Path:
    """Return the checkout's ``docker-compose.yml``. Absent when installed from a wheel."""
    return PACKAGE_ROOT.parent.parent / "docker-compose.yml"
