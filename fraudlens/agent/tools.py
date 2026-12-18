"""Tools the analyst (LLM or rule-based) can call. Every tool output is a list of FACTS with ids.

Why facts with ids? The final report must cite fact ids, and grounding.py checks that each
cited id exists and that every number in a claim really appears in the cited facts.
That makes the AI output traceable back to data.

Safety rules enforced here:
* The ground-truth label (is_fraud / fraud_pattern) and future-only data (chargebacks) are never exposed.
* History tools are point-in-time: they only see sessions BEFORE the alert.
* run_sql is read-only (SQLite opened with mode=ro + query_only) and SELECT-only.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from ..models import Detector
from ..rules import triggered

HIDDEN_COLUMNS = {"is_fraud", "fraud_pattern"}
FORBIDDEN_SQL = re.compile(r"\b(is_fraud|fraud_pattern|chargebacks?|sessions_raw|feedback)\b", re.I)
WRITE_SQL = re.compile(r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex)\b", re.I)
MAX_SQL_ROWS = 50


class ToolError(Exception):
    pass


def iso(ts: float) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def check_sql(query: str) -> str:
    """Return the cleaned query or raise ToolError. Pure function so it is easy to test."""
    q = query.strip().rstrip(";").strip()
    if ";" in q:
        raise ToolError("only one statement is allowed")
    if not re.match(r"^(select|with)\b", q, re.I):
        raise ToolError("only SELECT queries are allowed")
    if WRITE_SQL.search(q):
        raise ToolError("write/DDL keywords are not allowed")
    if FORBIDDEN_SQL.search(q):
        raise ToolError("labels, chargebacks (future data), raw and feedback tables are not available to the analyst")
    return q


class Toolbox:
    """One toolbox per alert investigation. Collects facts and a call trace."""

    def __init__(self, con_ro: sqlite3.Connection, detectors: dict[str, Detector], alert_session_id: str):
        self.con = con_ro
        self.detectors = detectors
        self.facts: dict[str, dict[str, Any]] = {}
        self.calls: list[dict[str, Any]] = []
        row = con_ro.execute("SELECT * FROM features WHERE session_id = ?", (alert_session_id,)).fetchone()
        if row is None:
            raise ToolError(f"unknown session {alert_session_id}")
        self.alert = dict(row)
        self.as_of = self.alert["ts"]

    # ---- helpers -------------------------------------------------------------------------
    def _fact(self, source: str, text: str, value: Any = None) -> dict[str, Any]:
        fid = f"F{len(self.facts) + 1}"
        fact = {"id": fid, "source": source, "text": text, "value": value}
        self.facts[fid] = fact
        return fact

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Dispatch by name (used by the LLM loop). Errors become a structured error result."""
        fn = {
            "get_session": self.get_session,
            "get_model_score": self.get_model_score,
            "get_account_history": self.get_account_history,
            "get_device_accounts": self.get_device_accounts,
            "run_sql": self.run_sql,
        }.get(name)
        t0 = time.perf_counter()
        try:
            if fn is None:
                raise ToolError(f"unknown tool {name}")
            out = fn(**args)
            ok = True
        except (ToolError, TypeError, sqlite3.Error) as e:
            out, ok = {"error": str(e)}, False
        self.calls.append({"tool": name, "args": args, "ok": ok, "ms": round((time.perf_counter() - t0) * 1000, 2),
                           "fact_ids": [f["id"] for f in out.get("facts", [])]})
        return out

    def _check_alert(self, session_id: str) -> None:
        if session_id != self.alert["session_id"]:
            raise ToolError(f"this investigation is about {self.alert['session_id']}; use run_sql for other sessions")

    # ---- tools ---------------------------------------------------------------------------
    def get_session(self, session_id: str) -> dict[str, Any]:
        self._check_alert(session_id)
        a = self.alert
        f = [
            self._fact("session", f"Session {a['session_id']} by account {a['account_id']} on device {a['device_id']} at {iso(a['ts'])}, IP country {a['ip_country']}"),
            self._fact("session", f"IP location is {a['ip_gps_km']:.1f} km from the GPS location", a["ip_gps_km"]),
            self._fact("session", f"VPN detected: {'yes' if a['vpn_flag'] else 'no'}; proxy score {a['proxy_score']:.3f}", a["proxy_score"]),
            self._fact("session", f"GPS accuracy {a['gps_accuracy_m']:.1f} m"
                       + (" (value was missing and imputed)" if a["gps_accuracy_imputed"] else ""), a["gps_accuracy_m"]),
            self._fact("session", f"Wi-Fi networks visible: {a['wifi_count']}", a["wifi_count"]),
            self._fact("session", f"Device emulator: {'yes' if a['is_emulator'] else 'no'}; rooted: {'yes' if a['is_rooted'] else 'no'}"),
            self._fact("session", f"Amount {a['amount']:.2f}, which is {a['amount_ratio']:.2f}x the account's prior average", a["amount"]),
            self._fact("session", f"Account age {a['account_age_days']:.1f} days; KYC level {a['kyc_level']}; {a['acct_prior_sessions']} prior sessions", a["account_age_days"]),
            self._fact("session", f"Speed since previous session {a['speed_kmh']:.1f} km/h", a["speed_kmh"]),
            self._fact("session", f"First time this account uses this device: {'yes' if a['new_device'] else 'no'}"),
            self._fact("session", f"Distinct accounts on this device in the last 7 days: {a['accounts_on_device_7d']}", a["accounts_on_device_7d"]),
        ]
        return {"facts": f}

    def get_model_score(self, session_id: str) -> dict[str, Any]:
        self._check_alert(session_id)
        det = self.detectors["gbm"]
        row = pd.DataFrame([self.alert])
        score = float(det.score(row)[0])
        facts = [self._fact("model", f"Gradient-boosting fraud score {score:.3f} (alert threshold {det.threshold:.3f})", score)]
        rules = triggered(row.iloc[0])
        for r in rules:
            facts.append(self._fact("rules", f"Rule '{r.name}' triggered: {r.description}", r.weight))
        if not rules:
            facts.append(self._fact("rules", "No baseline rule triggered"))
        return {"facts": facts}

    def get_account_history(self, account_id: str) -> dict[str, Any]:
        rows = self.con.execute(
            """SELECT session_id, ts, device_id, ip_country, vpn_flag, amount
               FROM features WHERE account_id = ? AND ts < ? ORDER BY ts DESC""",
            (account_id, self.as_of),
        ).fetchall()
        if not rows:
            return {"facts": [self._fact("history", f"Account {account_id} has no sessions before this alert", 0)]}
        df = pd.DataFrame([dict(r) for r in rows])
        countries = ", ".join(sorted(df.ip_country.unique()))
        facts = [
            self._fact("history", f"Account {account_id} had {len(df)} sessions before this alert, first at {iso(df.ts.min())}", len(df)),
            self._fact("history", f"Devices used before: {df.device_id.nunique()}; IP countries seen: {countries}", int(df.device_id.nunique())),
            self._fact("history", f"Median prior amount {df.amount.median():.2f}; max prior amount {df.amount.max():.2f}", float(df.amount.median())),
            self._fact("history", f"Prior sessions with VPN detected: {int(df.vpn_flag.sum())} of {len(df)}", int(df.vpn_flag.sum())),
        ]
        recent = df.head(5).assign(when=lambda d: d.ts.map(iso)).drop(columns="ts").to_dict("records")
        return {"facts": facts, "recent_sessions": recent}

    def get_device_accounts(self, device_id: str) -> dict[str, Any]:
        row = self.con.execute(
            """SELECT COUNT(DISTINCT account_id) AS n_acc, COUNT(*) AS n_sess
               FROM features WHERE device_id = ? AND ts < ? AND ts >= ? - 30*86400""",
            (device_id, self.as_of, self.as_of),
        ).fetchone()
        return {"facts": [self._fact(
            "device", f"Device {device_id} was used by {row['n_acc']} distinct accounts in {row['n_sess']} sessions during the 30 days before this alert",
            row["n_acc"])]}

    def run_sql(self, query: str) -> dict[str, Any]:
        q = check_sql(query)
        cur = self.con.execute(q)
        cols = [c[0] for c in cur.description]
        if HIDDEN_COLUMNS & {c.lower() for c in cols}:
            raise ToolError("query exposes hidden label columns")
        rows = [dict(zip(cols, r)) for r in cur.fetchmany(MAX_SQL_ROWS)]
        text = json.dumps(rows, default=str)
        if len(text) > 1500:
            text = text[:1500] + "...(truncated)"
        return {"facts": [self._fact("sql", f"SQL `{q[:200]}` returned {len(rows)} rows: {text}", len(rows))]}
