from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any, TypedDict

from ats_platform.core.repositories.connection import (
    SQLiteConnectionFactory,
    row_get_int,
    row_get_str,
    utc_now_str,
)


class CacheBreakdownEntry(TypedDict):
    """Per-(evaluator, model_name) entry count inside llm_evaluation_cache."""

    evaluator: str
    model_name: str
    count: int


class CacheStats(TypedDict):
    """Aggregated llm_evaluation_cache entry count and model breakdown."""

    total_entries: int
    breakdown: list[CacheBreakdownEntry]


class EvaluationCacheRepository:
    """Repository managing llm_evaluation_cache lookup, upsert, invalidation, and pruning."""

    def __init__(self, conn_factory: SQLiteConnectionFactory) -> None:
        self._conn_factory = conn_factory

    def get(
        self,
        description_hash: str,
        evaluator: str,
        model_name: str,
    ) -> dict[str, Any] | None:
        """Retrieve a cached structured LLM extraction payload if present and valid JSON."""
        if not description_hash or not evaluator or not model_name:
            return None
        with self._conn_factory.read_connection() as conn:
            row = conn.execute(
                """
                SELECT payload_json FROM llm_evaluation_cache
                WHERE description_hash = ? AND evaluator = ? AND model_name = ?
                LIMIT 1
                """,
                (description_hash, evaluator, model_name),
            ).fetchone()
        if row is None:
            return None
        try:
            parsed = json.loads(str(row["payload_json"]))
        except (ValueError, TypeError):
            return None
        return parsed if isinstance(parsed, dict) else None

    def upsert(
        self,
        description_hash: str,
        evaluator: str,
        model_name: str,
        payload: dict[str, Any],
    ) -> bool:
        """Persist a normalized JSON LLM extraction payload keyed by content hash and model."""
        if not description_hash or not evaluator or not model_name:
            return False
        normalized_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self._conn_factory.transaction() as conn:
            conn.execute(
                """
                INSERT INTO llm_evaluation_cache (
                    description_hash, evaluator, model_name, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(description_hash, evaluator, model_name) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    created_at = excluded.created_at
                """,
                (description_hash, evaluator, model_name, normalized_json, utc_now_str()),
            )
        return True

    def invalidate(
        self,
        *,
        description_hash: str | None = None,
        evaluator: str | None = None,
        model_name: str | None = None,
    ) -> int:
        """Delete cached evaluations matching at least one explicit key filter."""
        clauses: list[str] = []
        params: list[str] = []
        if description_hash:
            clauses.append("description_hash = ?")
            params.append(description_hash)
        if evaluator:
            clauses.append("evaluator = ?")
            params.append(evaluator)
        if model_name:
            clauses.append("model_name = ?")
            params.append(model_name)
        if not clauses:
            raise ValueError("invalidate requires at least one non-empty filter.")
        sql = f"DELETE FROM llm_evaluation_cache WHERE {' AND '.join(clauses)}"
        with self._conn_factory.transaction() as conn:
            cur = conn.execute(sql, params)
            return max(0, cur.rowcount)

    def clear_all(self) -> int:
        """Remove all rows from llm_evaluation_cache and return the deleted row count."""
        with self._conn_factory.transaction() as conn:
            cur = conn.execute("DELETE FROM llm_evaluation_cache")
            return max(0, cur.rowcount)

    def prune(
        self,
        *,
        max_age_days: int | None = 30,
        max_entries: int | None = None,
    ) -> int:
        """
        Prune stale or overflow entries from llm_evaluation_cache inside a single transaction.
        Returns total number of deleted rows.
        """
        if max_age_days is not None and max_age_days < 0:
            raise ValueError("max_age_days must be >= 0.")
        if max_entries is not None and max_entries < 0:
            raise ValueError("max_entries must be >= 0.")

        deleted = 0
        with self._conn_factory.transaction() as conn:
            if max_age_days is not None:
                cutoff = (datetime.now(UTC) - timedelta(days=max_age_days)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                cur = conn.execute(
                    "DELETE FROM llm_evaluation_cache WHERE created_at < ?",
                    (cutoff,),
                )
                deleted += max(0, cur.rowcount)
            if max_entries is not None:
                cur = conn.execute(
                    """
                    DELETE FROM llm_evaluation_cache
                    WHERE rowid NOT IN (
                        SELECT rowid FROM llm_evaluation_cache
                        ORDER BY created_at DESC, rowid DESC
                        LIMIT ?
                    )
                    """,
                    (max_entries,),
                )
                deleted += max(0, cur.rowcount)
        return deleted

    def count(self) -> int:
        """Return total number of entries currently stored in llm_evaluation_cache."""
        with self._conn_factory.read_connection() as conn:
            row = conn.execute("SELECT COUNT(*) FROM llm_evaluation_cache").fetchone()
            return int(row[0]) if row else 0

    def get_stats(self) -> CacheStats:
        """Return total entry count and breakdown grouped by (evaluator, model_name)."""
        with self._conn_factory.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT evaluator, model_name, COUNT(*) AS entry_count
                FROM llm_evaluation_cache
                GROUP BY evaluator, model_name
                ORDER BY evaluator ASC, model_name ASC
                """
            ).fetchall()
        breakdown: list[CacheBreakdownEntry] = [
            CacheBreakdownEntry(
                evaluator=row_get_str(row, "evaluator"),
                model_name=row_get_str(row, "model_name"),
                count=row_get_int(row, "entry_count"),
            )
            for row in rows
        ]
        total_entries = sum(entry["count"] for entry in breakdown)
        return CacheStats(total_entries=total_entries, breakdown=breakdown)

    def count_prunable(
        self,
        *,
        max_age_days: int | None = 30,
        max_entries: int | None = None,
    ) -> int:
        """Count rows that `prune()` would delete without mutating the database."""
        if max_age_days is not None and max_age_days < 0:
            raise ValueError("max_age_days must be >= 0.")
        if max_entries is not None and max_entries < 0:
            raise ValueError("max_entries must be >= 0.")

        with self._conn_factory.read_connection() as conn:
            total_row = conn.execute("SELECT COUNT(*) FROM llm_evaluation_cache").fetchone()
            total = int(total_row[0]) if total_row else 0
            expired = 0
            if max_age_days is not None:
                cutoff = (datetime.now(UTC) - timedelta(days=max_age_days)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                expired_row = conn.execute(
                    "SELECT COUNT(*) FROM llm_evaluation_cache WHERE created_at < ?",
                    (cutoff,),
                ).fetchone()
                expired = int(expired_row[0]) if expired_row else 0
            remaining_after_age = max(0, total - expired)
            overflow = max(0, remaining_after_age - max_entries) if max_entries is not None else 0
            return expired + overflow
