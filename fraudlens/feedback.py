"""Analyst feedback loop: record the human decision next to the AI verdict, then measure agreement."""
from __future__ import annotations

import json
import sqlite3
import time

import pandas as pd

from .config import TRACES_DIR

AI_TO_LABEL = {"likely_fraud": "fraud", "likely_legit": "legit", "needs_review": "review"}


def _ensure(con: sqlite3.Connection) -> None:
    con.execute("""CREATE TABLE IF NOT EXISTS feedback (
        session_id TEXT, ai_verdict TEXT, ai_backend TEXT, analyst_label TEXT, comment TEXT, created_ts INTEGER)""")


def latest_trace(session_id: str) -> dict | None:
    files = sorted(TRACES_DIR.glob(f"{session_id}_*.json"), key=lambda p: p.stat().st_mtime)
    return json.loads(files[-1].read_text(encoding="utf-8")) if files else None


def record(con: sqlite3.Connection, session_id: str, label: str, comment: str = "") -> dict:
    if label not in ("fraud", "legit"):
        raise ValueError("label must be 'fraud' or 'legit'")
    trace = latest_trace(session_id)
    if trace is None:
        raise ValueError(f"no AI investigation found for {session_id}; run `explain` first")
    _ensure(con)
    row = (session_id, trace["report"]["verdict"], trace["backend_used"], label, comment, int(time.time()))
    con.execute("INSERT INTO feedback VALUES (?, ?, ?, ?, ?, ?)", row)
    con.commit()
    return dict(zip(["session_id", "ai_verdict", "ai_backend", "analyst_label", "comment", "created_ts"], row))


def report(con: sqlite3.Connection) -> str:
    _ensure(con)
    df = pd.read_sql("SELECT * FROM feedback", con)
    if df.empty:
        return "No feedback yet."
    df["ai"] = df.ai_verdict.map(AI_TO_LABEL)
    decided = df[df.ai != "review"]
    agree = (decided.ai == decided.analyst_label).mean() if len(decided) else float("nan")
    table = pd.crosstab(df.ai_verdict, df.analyst_label)
    lines = [f"Feedback items: {len(df)}", f"Agreement on decided verdicts: {agree:.1%}", "",
             "AI verdict (rows) vs analyst label (columns):", table.to_string()]
    disagreements = decided[decided.ai != decided.analyst_label]
    if len(disagreements):
        lines += ["", "Disagreements (review these to improve rules/prompts):"]
        lines += [f"  {r.session_id}: AI {r.ai_verdict}, analyst {r.analyst_label} - {r.comment}" for r in disagreements.itertuples()]
    return "\n".join(lines)
