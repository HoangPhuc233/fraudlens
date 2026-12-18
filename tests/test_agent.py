import json
from types import SimpleNamespace as NS

import pytest

from fraudlens.agent import rule_analyst
from fraudlens.agent.grounding import numbers_in, validate
from fraudlens.agent.runner import investigate
from fraudlens.agent.tools import Toolbox, ToolError, check_sql


# ---------- SQL guard ------------------------------------------------------------------
@pytest.mark.parametrize("q", [
    "DELETE FROM sessions", "SELECT 1; DROP TABLE sessions", "UPDATE features SET amount = 0",
    "SELECT is_fraud FROM features", "SELECT * FROM chargebacks", "PRAGMA table_info(features)",
    "SELECT * FROM sessions_raw",
])
def test_sql_guard_rejects(q):
    with pytest.raises(ToolError):
        check_sql(q)


def test_sql_guard_allows_select():
    assert check_sql("SELECT COUNT(*) FROM features;") == "SELECT COUNT(*) FROM features"


def test_run_sql_blocks_label_columns_via_star(con_ro, detectors, alert_id):
    tb = Toolbox(con_ro, detectors, alert_id)
    out = tb.call("run_sql", {"query": "SELECT * FROM features LIMIT 1"})
    assert "error" in out and "hidden" in out["error"]


def test_readonly_connection_cannot_write(con_ro):
    import sqlite3

    with pytest.raises(sqlite3.Error):
        con_ro.execute("DELETE FROM features")


# ---------- tools never leak the label or the future -----------------------------------
def test_tools_do_not_leak_label(con_ro, detectors, alert_id):
    tb = Toolbox(con_ro, detectors, alert_id)
    a = tb.alert
    outs = [tb.call("get_session", {"session_id": alert_id}), tb.call("get_model_score", {"session_id": alert_id}),
            tb.call("get_account_history", {"account_id": a["account_id"]}),
            tb.call("get_device_accounts", {"device_id": a["device_id"]})]
    blob = json.dumps(outs, default=str).lower()
    assert "is_fraud" not in blob and "fraud_pattern" not in blob and "chargeback" not in blob


def test_history_is_before_alert(con_ro, detectors, alert_id):
    tb = Toolbox(con_ro, detectors, alert_id)
    out = tb.call("get_account_history", {"account_id": tb.alert["account_id"]})
    for s in out.get("recent_sessions", []):
        assert s["session_id"] < alert_id  # ids are assigned in time order


# ---------- grounding ------------------------------------------------------------------
FACTS = {"F1": {"text": "IP location is 9812.3 km from the GPS location"},
         "F2": {"text": "Gradient-boosting fraud score 0.912 (alert threshold 0.420)"}}


def test_numbers_ignore_ids():
    assert numbers_in("Per F12, session S0001234 moved 9,812.3 km") == [9812.3]


def test_grounded_report_passes():
    rep = {"verdict": "likely_fraud", "confidence": 0.9, "summary": "Score 0.912 and IP is far.",
           "evidence": [{"fact_ids": ["F1"], "claim": "IP is 9812 km away from GPS"},
                        {"fact_ids": ["F2"], "claim": "Score 0.912 above 0.42"}], "uncertainties": []}
    assert validate(rep, FACTS) == []


def test_invented_number_and_unknown_fact_fail():
    rep = {"verdict": "likely_fraud", "confidence": 1.4, "summary": "",
           "evidence": [{"fact_ids": ["F1"], "claim": "IP is 5000 km away"},
                        {"fact_ids": ["F9"], "claim": "device farm"}], "uncertainties": []}
    problems = " | ".join(validate(rep, FACTS))
    assert "5000" in problems and "F9" in problems and "confidence" in problems


def test_rule_analyst_is_grounded(con_ro, detectors, alert_id):
    tb = Toolbox(con_ro, detectors, alert_id)
    rep = rule_analyst.analyze(tb)
    assert validate(rep, tb.facts) == []
    assert [c["tool"] for c in tb.calls] == ["get_session", "get_model_score", "get_account_history", "get_device_accounts"]


# ---------- Claude loop with a fake client (no network, no API key) ---------------------
def _resp(content, stop="tool_use"):
    return NS(stop_reason=stop, content=content, usage=NS(input_tokens=1000, output_tokens=200))


def _tool(i, name, **inp):
    return NS(type="tool_use", id=f"tu_{i}", name=name, input=inp)


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append({**kw, "messages": list(kw["messages"])})  # snapshot: the loop keeps appending
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def _analyst(client):
    from fraudlens.agent.claude_analyst import ClaudeAnalyst

    return ClaudeAnalyst(client=client)


def _script(alert_id, claim):
    # get_session yields F1..F11 (F2 = IP distance); get_model_score yields F12 (score) + rules
    return [
        _resp([NS(type="text", text="Looking."), _tool(1, "get_session", session_id=alert_id),
               _tool(2, "get_model_score", session_id=alert_id)]),
        _resp([_tool(3, "submit_report", verdict="likely_fraud", confidence=0.85, summary="IP far from GPS and high model score.",
                     evidence=[{"fact_ids": ["F2"], "claim": claim}, {"fact_ids": ["F12"], "claim": "Model score above threshold"}],
                     uncertainties=["Single session only"], recommended_action="Escalate")]),
    ]


def test_claude_loop_happy_path(con_ro, detectors, alert_id):
    client = FakeClient(_script(alert_id, "IP location is far from GPS"))
    r = investigate(con_ro, detectors, alert_id, backend="claude", claude=_analyst(client), write_trace=False)
    assert r["backend_used"] == "claude" and r["grounded"] and r["fallback_reason"] is None
    assert r["usage"]["turns"] == 2 and r["cost_usd"] > 0
    # second request carries the tool results for BOTH tool calls in one user message
    last_user = client.requests[1]["messages"][-1]
    assert last_user["role"] == "user" and len(last_user["content"]) == 2
    assert client.requests[0]["output_config"] == {"effort": "low"}


def test_claude_ungrounded_falls_back(con_ro, detectors, alert_id):
    client = FakeClient(_script(alert_id, "IP is 123456 km from GPS"))
    r = investigate(con_ro, detectors, alert_id, backend="claude", claude=_analyst(client), write_trace=False)
    assert r["backend_used"] == "rule" and r["fallback_reason"].startswith("ungrounded")
    assert r["grounded"]


def test_claude_api_error_falls_back(con_ro, detectors, alert_id):
    client = FakeClient([ConnectionError("network down")])
    r = investigate(con_ro, detectors, alert_id, backend="claude", claude=_analyst(client), write_trace=False)
    assert r["backend_used"] == "rule" and "ConnectionError" in r["fallback_reason"]


def test_claude_refusal_falls_back(con_ro, detectors, alert_id):
    client = FakeClient([_resp([], stop="refusal")])
    r = investigate(con_ro, detectors, alert_id, backend="claude", claude=_analyst(client), write_trace=False)
    assert r["backend_used"] == "rule" and "refused" in r["fallback_reason"]
