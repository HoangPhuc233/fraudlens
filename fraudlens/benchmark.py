"""Benchmark: quality, latency and leakage experiments. Writes reports/benchmark.{md,json}."""
from __future__ import annotations

import json
import sqlite3
import time

import numpy as np
import pandas as pd

from .config import MODEL_PATH, REPORTS_DIR
from .features import FEATURES, load_features
from .metrics import best_f1_threshold, classification_report
from .models import Detector, fit_detectors, make_gbm, save, time_split


def _latency(det: Detector, df: pd.DataFrame) -> dict[str, float]:
    t0 = time.perf_counter()
    det.score(df)
    batch_ms_per_1k = (time.perf_counter() - t0) * 1000 / len(df) * 1000
    singles = []
    for i in range(min(200, len(df))):
        row = df.iloc[[i]]
        t0 = time.perf_counter()
        det.score(row)
        singles.append((time.perf_counter() - t0) * 1000)
    return {"batch_ms_per_1k": batch_ms_per_1k, "single_p50_ms": float(np.percentile(singles, 50)),
            "single_p95_ms": float(np.percentile(singles, 95))}


def leakage_experiments(con: sqlite3.Connection, df: pd.DataFrame) -> list[dict]:
    """Show how leakage inflates metrics. Same model (GBM), three setups."""
    cb = pd.read_sql("SELECT session_id, 1 AS has_chargeback FROM chargebacks GROUP BY session_id", con)
    df = df.merge(cb, on="session_id", how="left").fillna({"has_chargeback": 0})
    out = []

    def run(name: str, train, val, test, feats, note):
        m = make_gbm().fit(train[feats].astype(float), train.is_fraud)
        t = best_f1_threshold(val.is_fraud, m.predict_proba(val[feats].astype(float))[:, 1])
        r = classification_report(test.is_fraud, m.predict_proba(test[feats].astype(float))[:, 1], t)
        out.append({"setup": name, "note": note, **{k: r[k] for k in ("precision", "recall", "f1", "pr_auc")}})

    tr, va, te = time_split(df)
    run("correct: time split, point-in-time features", tr, va, te, FEATURES, "what you can expect in production")
    run("leak 1: + has_chargeback feature", tr, va, te, FEATURES + ["has_chargeback"],
        "chargebacks arrive 5-40 days later; not available when deciding")

    # Random split by row: same accounts/devices appear in train and test.
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(df))
    a, b = int(0.6 * len(df)), int(0.75 * len(df))
    shuffled = df.iloc[perm]
    run("leak 2: random row split", shuffled.iloc[:a], shuffled.iloc[a:b], shuffled.iloc[b:], FEATURES,
        "future rows of the same account/device in training")
    return out


def run_benchmark(con: sqlite3.Connection) -> dict:
    df = load_features(con)
    train, val, test = time_split(df)
    dets = fit_detectors(train, val)
    save(dets, MODEL_PATH)

    results = []
    for name, det in dets.items():
        rep = classification_report(test.is_fraud, det.score(test), det.threshold)
        results.append({"model": name, **rep, **_latency(det, test)})

    by_pattern = []
    pat = pd.read_sql("SELECT session_id, fraud_pattern FROM sessions", con)
    t = test.merge(pat, on="session_id").reset_index(drop=True)
    for name, det in dets.items():
        flagged = det.score(t) >= det.threshold  # positional, aligned with t's 0..n-1 index
        for p, g in t[t.is_fraud == 1].groupby("fraud_pattern"):
            by_pattern.append({"model": name, "pattern": p, "n": len(g), "recall": float(flagged[g.index].mean())})

    summary = {
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "fraud_rate": {"train": float(train.is_fraud.mean()), "val": float(val.is_fraud.mean()), "test": float(test.is_fraud.mean())},
        "results": results,
        "recall_by_pattern": by_pattern,
        "leakage": leakage_experiments(con, df),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (REPORTS_DIR / "benchmark.md").write_text(to_markdown(summary), encoding="utf-8")
    return summary


def to_markdown(s: dict) -> str:
    L = ["# Detector benchmark", "",
         f"Rows - train {s['rows']['train']:,}, val {s['rows']['val']:,}, test {s['rows']['test']:,}. "
         f"Fraud rate - train {s['fraud_rate']['train']:.2%}, val {s['fraud_rate']['val']:.2%}, test {s['fraud_rate']['test']:.2%}.",
         "", "Threshold chosen on the validation set (best F1); all numbers below are on the held-out **future** test set.", "",
         "| model | precision | recall | F1 | FPR | PR-AUC | ROC-AUC | alerts | batch ms / 1k rows | single p95 ms |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["results"]:
        L.append(f"| {r['model']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['fpr']:.4f} | "
                 f"{r['pr_auc']:.3f} | {r['roc_auc']:.3f} | {r['tp'] + r['fp']} | {r['batch_ms_per_1k']:.2f} | {r['single_p95_ms']:.2f} |")
    L += ["", "## Recall by fraud pattern (test set)", "", "| model | pattern | fraud sessions | recall |", "|---|---|---|---|"]
    for r in s["recall_by_pattern"]:
        L.append(f"| {r['model']} | {r['pattern']} | {r['n']} | {r['recall']:.3f} |")
    L += ["", "## Leakage experiment (GBM)", "",
          "| setup | precision | recall | F1 | PR-AUC | why |", "|---|---|---|---|---|---|"]
    for r in s["leakage"]:
        L.append(f"| {r['setup']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['pr_auc']:.3f} | {r['note']} |")
    L += ["", "Leaky setups look better on paper but cannot be reproduced in production. "
          "Only the first row is an honest estimate.", ""]
    return "\n".join(L)
