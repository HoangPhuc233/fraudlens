"""Evaluate an analyst backend on a fixed set of alerts with known labels.

Alert set (fixed seed, test period only):
* half "clear" alerts: model score >= threshold
* half "gray-zone" cases: 0.05 <= score < threshold (where an analyst's help matters most)

Metrics: coverage (share not sent to needs_review), precision / recall of likely_fraud,
accuracy on decided cases, grounding rate, fallback rate, latency p50/p95, cost per alert.
"""
from __future__ import annotations

import json
import sqlite3

import numpy as np
import pandas as pd

from ..config import REPORTS_DIR
from ..features import load_features
from ..models import time_split
from .runner import investigate


def build_alert_set(con: sqlite3.Connection, detectors, n: int = 60, seed: int = 42) -> pd.DataFrame:
    df = load_features(con)
    _, _, test = time_split(df)
    det = detectors["gbm"]
    test = test.assign(score=det.score(test))
    clear = test[test.score >= det.threshold]
    gray = test[(test.score >= 0.05) & (test.score < det.threshold)]
    k = n // 2
    picked = pd.concat([clear.sample(min(k, len(clear)), random_state=seed),
                        gray.sample(min(n - k, len(gray)), random_state=seed)])
    return picked[["session_id", "score", "is_fraud"]].reset_index(drop=True)


def evaluate(con_rw: sqlite3.Connection, con_ro: sqlite3.Connection, detectors, backend: str,
             n: int = 60, claude=None) -> dict:
    alerts = build_alert_set(con_rw, detectors, n)
    rows = []
    for a in alerts.itertuples():
        r = investigate(con_ro, detectors, a.session_id, backend=backend, claude=claude)
        rows.append({"session_id": a.session_id, "label": int(a.is_fraud), "score": float(a.score),
                     "verdict": r["report"]["verdict"], "confidence": r["report"]["confidence"],
                     "backend_used": r["backend_used"], "fallback": r["fallback_reason"] is not None,
                     "grounded": r["grounded"], "latency_ms": r["latency_ms"], "cost_usd": r["cost_usd"],
                     "n_tool_calls": len(r["tool_calls"])})
    res = pd.DataFrame(rows)
    decided = res[res.verdict != "needs_review"]
    pred_fraud = decided.verdict == "likely_fraud"
    tp = int(((decided.label == 1) & pred_fraud).sum())
    fp = int(((decided.label == 0) & pred_fraud).sum())
    fraud_total = int(res.label.sum())
    summary = {
        "backend": backend, "n_alerts": len(res), "n_fraud": fraud_total,
        "coverage": float(len(decided) / len(res)),
        "accuracy_on_decided": float(((decided.verdict == "likely_fraud") == (decided.label == 1)).mean()) if len(decided) else float("nan"),
        "fraud_precision": tp / (tp + fp) if tp + fp else float("nan"),
        "fraud_recall_auto": tp / fraud_total if fraud_total else float("nan"),
        "missed_fraud_called_legit": int(((decided.label == 1) & (decided.verdict == "likely_legit")).sum()),
        "fraud_sent_to_review": int(((res.label == 1) & (res.verdict == "needs_review")).sum()),
        "grounded_rate": float(res.grounded.mean()),
        "fallback_rate": float(res.fallback.mean()),
        "latency_p50_ms": float(np.percentile(res.latency_ms, 50)),
        "latency_p95_ms": float(np.percentile(res.latency_ms, 95)),
        "avg_tool_calls": float(res.n_tool_calls.mean()),
        "cost_per_alert_usd": float(res.cost_usd.mean()),
        "backends_used": res.backend_used.value_counts().to_dict(),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"agent_eval_{backend}.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    (REPORTS_DIR / f"agent_eval_{backend}.md").write_text(to_markdown(summary), encoding="utf-8")
    return summary


def to_markdown(s: dict) -> str:
    L = [f"# Analyst eval - backend `{s['backend']}`", "",
         f"{s['n_alerts']} alerts from the test period ({s['n_fraud']} truly fraud): half above the model threshold, half in the gray zone.",
         "", "| metric | value |", "|---|---|"]
    fmt = {"coverage": "{:.1%}", "accuracy_on_decided": "{:.1%}", "fraud_precision": "{:.1%}", "fraud_recall_auto": "{:.1%}",
           "grounded_rate": "{:.1%}", "fallback_rate": "{:.1%}", "latency_p50_ms": "{:.1f}", "latency_p95_ms": "{:.1f}",
           "avg_tool_calls": "{:.1f}", "cost_per_alert_usd": "${:.4f}"}
    for k, f in fmt.items():
        L.append(f"| {k} | {f.format(s[k])} |")
    L += [f"| missed_fraud_called_legit | {s['missed_fraud_called_legit']} |",
          f"| fraud_sent_to_review | {s['fraud_sent_to_review']} |",
          f"| backends_used | {s['backends_used']} |", "",
          "coverage = share of alerts the analyst decided without a human; the rest go to `needs_review`.", ""]
    return "\n".join(L)
