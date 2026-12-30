from __future__ import annotations

import atexit
import copy
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import requests.adapters

import ats_platform.ai.ollama_evaluator as ollama_evaluator
from ats_platform.ai.semantic_matcher import SemanticMatcher
from ats_platform.core.config import load_candidate_profile, load_evaluation_criteria
from ats_platform.core.db import DatabaseManager
from ats_platform.core.schemas import JobRecord, JobStatus, PipelineStage, WorkModality

# Anchor to the workspace data/ats_platform.db path independently of config module reloads.
_REAL_DB_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "ats_platform.db"
).resolve()
_GUARD_TMP_DIR = tempfile.mkdtemp(prefix="ats_pytest_db_guard_")
_GUARD_DB_PATH = Path(_GUARD_TMP_DIR) / "guard_ats_platform.db"
atexit.register(lambda: shutil.rmtree(_GUARD_TMP_DIR, ignore_errors=True))

_ORIGINAL_DB_INIT = DatabaseManager.__init__


def _guarded_db_init(self: DatabaseManager, db_path: Path | str | None = None) -> None:
    target = _GUARD_DB_PATH if db_path is None else Path(db_path)
    if target.resolve() == _REAL_DB_PATH:
        target = _GUARD_DB_PATH
    _ORIGINAL_DB_INIT(self, target)


# Install DB redirect immediately at conftest import time so module-level
# `app = create_app()` in ats_platform.api.server never touches data/ats_platform.db.
DatabaseManager.__init__ = _guarded_db_init  # type: ignore[method-assign]


@pytest.fixture(autouse=True)
def _block_live_http_and_remote_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block live HTTP traffic, remote embeddings, and cross-test Ollama health cache."""

    def _forbid_http(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Live HTTP requests are forbidden in offline unit tests.")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", _forbid_http)
    monkeypatch.setattr(SemanticMatcher, "_ensure_model", lambda self, allow_remote=False: None)
    monkeypatch.setattr(ollama_evaluator, "_HEALTH_CACHE", {})


@pytest.fixture
def demo_profile() -> dict[str, Any]:
    """Deep copy of the anonymized candidate_profile.example.json fixture."""
    return copy.deepcopy(load_candidate_profile(demo_mode=True))


@pytest.fixture
def demo_criteria() -> dict[str, Any]:
    """Deep copy of the anonymized evaluation_criteria.example.json fixture."""
    return copy.deepcopy(load_evaluation_criteria(demo_mode=True))


@pytest.fixture
def tmp_db(tmp_path: Path) -> DatabaseManager:
    """Isolated temporary SQLite database per test."""
    return DatabaseManager(tmp_path / "ats_test.db")


@pytest.fixture
def job_factory() -> Callable[..., JobRecord]:
    """Factory producing valid JobRecord instances with sensible Porto entry-level defaults."""
    counter = 0

    def _make(**overrides: Any) -> JobRecord:
        nonlocal counter
        counter += 1
        default_desc = (
            "We are looking for a Junior .NET Backend Developer to join our engineering team "
            "in Porto, Portugal. You will design and maintain RESTful APIs using C#, ASP.NET Core, "
            "and Microsoft SQL Server, write clean automated tests, collaborate via Git, and work "
            "on Linux-based CI/CD pipelines. English is our working language."
        )
        defaults: dict[str, Any] = {
            "id": f"job{counter:06d}",
            "title": "Junior .NET Backend Developer",
            "company": "Acme Tech",
            "location": "Porto, Portugal",
            "country": "Portugal",
            "url": f"https://example.com/jobs/{counter}",
            "source": "Greenhouse",
            "sources": ["Greenhouse"],
            "work_modality": WorkModality.HYBRID,
            "status": JobStatus.PENDING,
            "pipeline_stage": PipelineStage.TODO,
            "description": default_desc,
            "incomplete_description": False,
        }
        defaults.update(overrides)
        return JobRecord(**defaults)

    return _make
