"""Run SQL data-quality checks and build the clean table."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from .db import read_sql_file, split_statements

# Checks that are expected to find something and are handled by clean.sql, vs. checks
# that must be zero for the pipeline to be trusted.
HANDLED_BY_CLEANING = {"duplicate_session_id", "null_gps_accuracy", "proxy_score_out_of_range", "negative_amount"}
INFORMATIONAL = {"chargeback_known_only_later"}


@dataclass
class CheckResult:
    name: str
    failing: int
    total: int

    @property
    def status(self) -> str:
        if self.failing == 0:
            return "PASS"
        if self.name in HANDLED_BY_CLEANING:
            return "FIXED_BY_CLEANING"
        if self.name in INFORMATIONAL:
            return "LEAKAGE_RISK"
        return "FAIL"

    @property
    def pct(self) -> float:
        return 100.0 * self.failing / self.total if self.total else 0.0


def run_checks(con: sqlite3.Connection) -> list[CheckResult]:
    results = []
    for stmt in split_statements(read_sql_file("quality_checks.sql")):
        name, failing, total = con.execute(stmt).fetchone()
        results.append(CheckResult(name, int(failing or 0), int(total or 0)))
    return results


def build_clean_table(con: sqlite3.Connection) -> None:
    con.executescript(read_sql_file("clean.sql"))
    con.commit()


def format_results(results: list[CheckResult]) -> str:
    lines = [f"{'check':32} {'status':18} {'rows':>8} {'%':>7}"]
    for r in results:
        lines.append(f"{r.name:32} {r.status:18} {r.failing:>8} {r.pct:>6.2f}%")
    return "\n".join(lines)
