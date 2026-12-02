"""Per-run SQLite snapshots with a restricted analyst query interface."""
import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

VIEWS = {"matches", "issues"}
FUNCTIONS = {"count", "sum", "avg", "min", "max", "abs", "round", "lower", "upper", "coalesce", "like"}


def save_snapshot(path, matches, issues):
    with closing(sqlite3.connect(path)) as connection, connection:
        matches.to_sql("matches", connection, index=False, if_exists="fail",
                       dtype={"score": "REAL", "delta_cents": "INTEGER"})
        issues.to_sql("issues", connection, index=False, if_exists="fail", dtype={"cents": "INTEGER"})
        connection.execute("""CREATE TABLE audit (
            at TEXT NOT NULL, tool TEXT NOT NULL, status TEXT NOT NULL, details TEXT NOT NULL
        )""")


def audit(path, tool, status, details=None):
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("INSERT INTO audit VALUES (?, ?, ?, ?)",
                           (datetime.now(timezone.utc).isoformat(), tool, status,
                            json.dumps(details or {}, ensure_ascii=False)))


def authorize(action, arg1, arg2, db, trigger):
    allowed = (
        action == sqlite3.SQLITE_SELECT
        or (action == sqlite3.SQLITE_READ and arg1 in VIEWS and db in ("main", None))
        or (action == sqlite3.SQLITE_FUNCTION and arg2 in FUNCTIONS)
    )
    return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY


def query(path, sql):
    if not isinstance(sql, str) or len(sql) > 2000 or not re.match(r"\s*SELECT\b", sql, re.I):
        raise ValueError("A single SELECT statement is required")
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=1)
    try:
        connection.execute("PRAGMA query_only = ON")
        connection.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 32)
        connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 128_000)
        connection.set_authorizer(authorize)
        calls = 0

        def budget():
            nonlocal calls
            calls += 1
            return int(calls > 200)

        connection.set_progress_handler(budget, 1000)
        cursor = connection.execute(sql)
        columns = [item[0] for item in cursor.description]
        rows = cursor.fetchmany(101)
        return {"columns": columns, "rows": [list(row) for row in rows[:100]],
                "truncated": len(rows) > 100}
    except sqlite3.Error:
        raise ValueError("Query rejected or exceeded its execution budget") from None
    finally:
        connection.close()
