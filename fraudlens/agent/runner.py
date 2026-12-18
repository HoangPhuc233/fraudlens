"""Run an investigation with fallback, validate grounding, and write a trace file."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from ..config import CLAUDE_MODEL, PRICES, TRACES_DIR
from . import rule_analyst
from .grounding import validate
from .tools import Toolbox


def claude_available() -> bool:
    """Cheap check before trying the API. A failing call still falls back safely."""
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return (Path.home() / ".config" / "anthropic").exists()


def cost_usd(usage: dict[str, Any], model: str = CLAUDE_MODEL) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return usage.get("input_tokens", 0) / 1e6 * pin + usage.get("output_tokens", 0) / 1e6 * pout


def investigate(con_ro, detectors, session_id: str, backend: str = "auto",
                claude=None, write_trace: bool = True) -> dict[str, Any]:
    """backend: 'rule' | 'claude' | 'auto' (claude if credentials exist, else rule)."""
    t0 = time.perf_counter()
    tb = Toolbox(con_ro, detectors, session_id)
    used, fallback_reason, usage, report, problems = "rule", None, {}, None, []

    want_claude = backend == "claude" or (backend == "auto" and (claude is not None or claude_available()))
    if want_claude:
        try:
            if claude is None:
                from .claude_analyst import ClaudeAnalyst

                claude = ClaudeAnalyst()
            report = claude.analyze(tb)
            usage = dict(claude.usage)
            problems = validate(report, tb.facts)
            if problems:
                fallback_reason = "ungrounded: " + "; ".join(problems[:3])
                report = None
            else:
                used = "claude"
        except Exception as e:  # any API / network / parsing failure -> deterministic fallback
            fallback_reason = f"{type(e).__name__}: {str(e)[:200]}"
            usage = dict(getattr(claude, "usage", {}) or {})
            report = None

    if report is None:
        report = rule_analyst.analyze(tb)
        problems = validate(report, tb.facts)

    result = {
        "session_id": session_id,
        "backend_requested": backend,
        "backend_used": used,
        "fallback_reason": fallback_reason,
        "report": report,
        "grounding_problems": problems,
        "grounded": not problems,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "usage": usage,
        "cost_usd": round(cost_usd(usage), 6) if usage else 0.0,
        "tool_calls": tb.calls,
        "facts": list(tb.facts.values()),
    }
    if write_trace:
        TRACES_DIR.mkdir(parents=True, exist_ok=True)
        path = TRACES_DIR / f"{session_id}_{used}_{int(time.time() * 1000)}.json"
        path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        result["trace_path"] = str(path)
    return result


def format_result(r: dict[str, Any]) -> str:
    rep = r["report"]
    facts = {f["id"]: f["text"] for f in r["facts"]}
    lines = [
        f"Session {r['session_id']}  ->  {rep['verdict'].upper()}  (confidence {rep['confidence']})",
        f"Backend: {r['backend_used']}" + (f"  [fallback: {r['fallback_reason']}]" if r["fallback_reason"] else ""),
        f"Grounded: {r['grounded']}  Latency: {r['latency_ms']} ms  Cost: ${r['cost_usd']}",
        f"Summary: {rep.get('summary', '')}", "Evidence:",
    ]
    for ev in rep.get("evidence", []):
        lines.append(f"  - {ev['claim']}")
        for fid in ev["fact_ids"]:
            lines.append(f"      [{fid}] {facts.get(fid, '??')}")
    lines.append("Uncertainties:")
    lines += [f"  - {u}" for u in rep.get("uncertainties", [])] or ["  - none stated"]
    lines.append(f"Recommended action: {rep.get('recommended_action', '')}")
    if r.get("trace_path"):
        lines.append(f"Trace: {r['trace_path']}")
    return "\n".join(lines)
