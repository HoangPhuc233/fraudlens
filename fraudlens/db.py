"""Thin SQLite helpers."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .config import DB_PATH, SQL_DIR


def connect(db_path: Path = DB_PATH, read_only: bool = False) -> sqlite3.Connection:
    if read_only:
        con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
        con.execute("PRAGMA query_only = 1")
    else:
        con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    return con


def read_sql_file(name: str) -> str:
    return (SQL_DIR / name).read_text(encoding="utf-8")


def split_statements(sql: str) -> list[str]:
    """Split a .sql file on ';' and drop comment-only chunks (no ';' inside strings here)."""
    out = []
    for chunk in sql.split(";"):
        body = "\n".join(line for line in chunk.splitlines() if not line.strip().startswith("--")).strip()
        if body:
            out.append(body)
    return out
