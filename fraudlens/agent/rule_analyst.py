"""Deterministic analyst: same tools, same report format, no LLM.

Used (1) as the baseline the LLM must beat, and (2) as the fallback when the LLM
is unavailable, too slow, refuses, or returns an ungrounded report.
"""
from __future__ import annotations

from typing import Any

from .tools import Toolbox


def analyze(tb: Toolbox) -> dict[str, Any]:
    a = tb.alert
    sid = a["session_id"]
    # go through tb.call so the rule path is traced exactly like the LLM path
    session = tb.call("get_session", {"session_id": sid})["facts"]
    score_facts = tb.call("get_model_score", {"session_id": sid})["facts"]
    hist = tb.call("get_account_history", {"account_id": a["account_id"]})["facts"]
    dev = tb.call("get_device_accounts", {"device_id": a["device_id"]})["facts"]
    by_prefix = {f["text"].split(" ")[0]: f for f in session}

    score_fact = score_facts[0]
    p = float(score_fact["value"])
    threshold = tb.detectors["gbm"].threshold
    rule_facts = [f for f in score_facts[1:] if f["text"].startswith("Rule '")]
    n_rules = len(rule_facts)

    if p >= 0.8 or (p >= threshold and n_rules >= 2):
        verdict, confidence = "likely_fraud", round(min(0.95, 0.5 + p / 2), 2)
    elif p < threshold * 0.3 and n_rules == 0:
        verdict, confidence = "likely_legit", round(min(0.95, 1 - p), 2)
    else:
        verdict, confidence = "needs_review", 0.5

    evidence = [{"fact_ids": [score_fact["id"]], "claim": f"Model score is {p:.3f} against a threshold of {threshold:.3f}"}]
    for f in rule_facts[:4]:
        evidence.append({"fact_ids": [f["id"]], "claim": f["text"]})
    if verdict == "likely_fraud" and len(evidence) < 3:
        # model-only call: add the raw signals so a human can see what drove the score
        for key in ("IP", "Amount", "Distinct"):
            f = by_prefix.get(key)
            if f:
                evidence.append({"fact_ids": [f["id"]], "claim": f["text"]})
        evidence.append({"fact_ids": [dev[0]["id"]], "claim": dev[0]["text"]})
    if verdict == "likely_legit":
        evidence.append({"fact_ids": [hist[0]["id"]], "claim": "Account has prior history and no baseline rule fired"})

    uncertainties = []
    if a["acct_prior_sessions"] < 3:
        uncertainties.append("Little account history, so behaviour baselines are weak.")
    if a["vpn_flag"] and a["ip_gps_km"] < 100:
        uncertainties.append("VPN detected but IP and GPS agree; could be a privacy VPN.")
    if a["vpn_flag"] and a["accounts_on_device_7d"] <= 1 and not a["is_emulator"] and a["gps_accuracy_m"] not in (1.0, 5.0):
        uncertainties.append("Only network signals look odd; device and GPS look normal (common for legit VPN users).")
    if (p >= threshold) != (n_rules >= 2):
        uncertainties.append("Model score and rule count disagree.")
    if a["gps_accuracy_imputed"]:
        uncertainties.append("GPS accuracy was missing and imputed.")

    action = {"likely_fraud": "Block the transaction and escalate to an analyst for confirmation.",
              "likely_legit": "Allow; no action needed.",
              "needs_review": "Send to the manual review queue."}[verdict]
    fired = ", ".join(f["text"].split("'")[1] for f in rule_facts) or "none"
    summary = f"Model score {p:.3f}; baseline rules fired: {fired}."
    return {"session_id": sid, "verdict": verdict, "confidence": confidence, "summary": summary,
            "evidence": evidence, "uncertainties": uncertainties, "recommended_action": action}
