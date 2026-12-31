from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ats_platform.core.config import DB_PATH


def utc_now_str() -> str:
    """Return current UTC timestamp formatted as YYYY-MM-DD HH:MM:SS."""
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")


def safe_json_loads_list(raw: Any) -> list[str]:
    """Parse a JSON array or Python list into a cleaned list of non-empty strings."""
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except (ValueError, TypeError):
        pass
    return []


def escape_like_pattern(raw: str) -> str:
    """Escape SQL LIKE wildcards (%, _) and backslash for use with ESCAPE '\\'."""
    return raw.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a sqlite3.Row into a plain mutable dictionary."""
    return dict(row)


def _row_lookup(row: sqlite3.Row | Mapping[str, Any], key: str, default: Any) -> Any:
    if isinstance(row, sqlite3.Row):
        try:
            value = row[key]
        except (IndexError, KeyError):
            return default
    else:
        value = row.get(key, default)
    return default if value is None else value


def row_get_str(row: sqlite3.Row | Mapping[str, Any], key: str, default: str = "") -> str:
    """Safely extract a string column value from a Row or Mapping."""
    value = _row_lookup(row, key, default)
    return str(value)


def row_get_int(row: sqlite3.Row | Mapping[str, Any], key: str, default: int = 0) -> int:
    """Safely extract an integer column value from a Row or Mapping."""
    value = _row_lookup(row, key, default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def row_get_float(row: sqlite3.Row | Mapping[str, Any], key: str, default: float = 0.0) -> float:
    """Safely extract a float column value from a Row or Mapping."""
    value = _row_lookup(row, key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def row_get_bool(row: sqlite3.Row | Mapping[str, Any], key: str, default: bool = False) -> bool:
    """Safely extract a boolean column value from a Row or Mapping."""
    value = _row_lookup(row, key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("1", "true", "yes", "on"):
            return True
        if norm in ("0", "false", "no", "off", ""):
            return False
    return bool(value)


class SQLiteConnectionFactory:
    """Thread-safe SQLite connection factory with WAL mode, busy_timeout, and safe transactions."""

    def __init__(self, db_path: Path | str = DB_PATH, busy_timeout_ms: int = 30000) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.busy_timeout_ms = max(1000, int(busy_timeout_ms))
        self.lock = threading.RLock()

    def _open_raw_connection(self, *, autocommit_manual_tx: bool = False) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=max(5.0, self.busy_timeout_ms / 1000.0),
            check_same_thread=False,
            isolation_level=None if autocommit_manual_tx else "DEFERRED",
        )
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout={int(self.busy_timeout_ms)};")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def enable_wal(self) -> str:
        """Enable Write-Ahead Logging (WAL) journal mode and return the active mode string."""
        with self.lock, self.get_connection() as conn:
            row = conn.execute("PRAGMA journal_mode=WAL;").fetchone()
            return str(row[0]).lower() if row else ""

    @contextmanager
    def get_connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a managed SQLite connection that commits on exit and rolls back on error."""
        conn = self._open_raw_connection(autocommit_manual_tx=False)
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        """
        Yield a lock-free SQLite connection for concurrent WAL reads.
        Any accidental uncommitted transaction is rolled back before closing.
        """
        conn = self._open_raw_connection(autocommit_manual_tx=False)
        try:
            yield conn
        finally:
            try:
                if conn.in_transaction:
                    conn.rollback()
            finally:
                conn.close()

    @contextmanager
    def transaction(self, *, immediate: bool = True) -> Iterator[sqlite3.Connection]:
        """
        Execute an atomic write transaction under the instance RLock.
        Uses BEGIN IMMEDIATE by default so concurrent connections queue via busy_timeout
        instead of failing mid-write with SQLITE_BUSY_SNAPSHOT.
        """
        with self.lock:
            conn = self._open_raw_connection(autocommit_manual_tx=True)
            begin_sql = "BEGIN IMMEDIATE;" if immediate else "BEGIN;"
            try:
                conn.execute(begin_sql)
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def explain_query_plan(
        self,
        sql: str,
        params: Sequence[Any] | Mapping[str, Any] = (),
    ) -> list[str]:
        """Return EXPLAIN QUERY PLAN detail lines for a single read-only SQL statement."""
        statement = sql.strip()
        if not statement or ";" in statement.rstrip(";"):
            raise ValueError("explain_query_plan expects a single SQL statement without ';'.")
        clean_sql = statement.rstrip(";")
        with self.read_connection() as conn:
            rows = conn.execute(f"EXPLAIN QUERY PLAN {clean_sql}", params).fetchall()
            return [row_get_str(row, "detail") for row in rows]
