"""Validate an analyst report against the facts that tools actually returned.

A report is accepted only if:
* verdict / confidence are well-formed
* every evidence item cites existing fact ids
* every number written in a claim (or in the summary) appears in the cited facts (summary: any fact)
* a 'likely_fraud' verdict has at least 2 pieces of evidence
"""
from __future__ import annotations

import re
from typing import Any

VERDICTS = ("likely_fraud", "likely_legit", "needs_review")
ID_TOKEN = re.compile(r"\b[FSAD]\d+\b")            # fact / session / account / device ids
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def numbers_in(text: str) -> list[float]:
    cleaned = ID_TOKEN.sub(" ", text.replace(",", ""))
    return [float(n) for n in NUMBER.findall(cleaned)]


def _supported(n: float, pool: list[float]) -> bool:
    return any(abs(n - p) <= max(0.05, 0.02 * abs(p)) for p in pool)


def validate(report: dict[str, Any], facts: dict[str, dict[str, Any]]) -> list[str]:
    """Return a list of problems. Empty list = grounded and well-formed."""
    problems: list[str] = []
    if report.get("verdict") not in VERDICTS:
        problems.append(f"invalid verdict {report.get('verdict')!r}")
    conf = report.get("confidence")
    if not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
        problems.append(f"confidence must be a number in [0, 1], got {conf!r}")
    evidence = report.get("evidence") or []
    if report.get("verdict") == "likely_fraud" and len(evidence) < 2:
        problems.append("likely_fraud needs at least 2 evidence items")
    if report.get("verdict") in ("likely_fraud", "likely_legit") and not evidence:
        problems.append("a decided verdict needs evidence")
    if not isinstance(report.get("uncertainties", []), list):
        problems.append("uncertainties must be a list")

    for i, ev in enumerate(evidence):
        ids = ev.get("fact_ids") or []
        missing = [f for f in ids if f not in facts]
        if not ids:
            problems.append(f"evidence[{i}] cites no fact")
        if missing:
            problems.append(f"evidence[{i}] cites unknown facts {missing}")
        pool = [n for f in ids if f in facts for n in numbers_in(facts[f]["text"])]
        for n in numbers_in(ev.get("claim", "")):
            if not _supported(n, pool):
                problems.append(f"evidence[{i}] number {n:g} not found in cited facts {ids}")

    all_numbers = [n for f in facts.values() for n in numbers_in(f["text"])]
    for n in numbers_in(report.get("summary", "")):
        if not _supported(n, all_numbers):
            problems.append(f"summary number {n:g} not found in any fact")
    return problems
