"""LLM analyst: Claude investigates an alert with tools and submits a structured report.

We write the tool loop ourselves (Messages API) instead of a hosted agent because the
loop must be fully traceable (every tool call logged), must stay inside our read-only
database, and needs a deterministic fallback.
"""
from __future__ import annotations

import json
import time
from typing import Any

from ..config import CLAUDE_EFFORT, CLAUDE_MODEL
from .tools import Toolbox

SYSTEM = """You are a fraud analyst assistant for a geolocation-compliance team.
You investigate ONE alert (a location-check session) using the tools, then call submit_report exactly once.

Rules:
- Use only information returned by the tools. Every tool result is a list of facts with ids like F3.
- Every evidence item must cite the fact ids it relies on. Only write numbers that appear in the cited facts.
- Legit users also use VPNs and travel. Do not call fraud on a single network signal.
- If signals conflict or evidence is thin, use verdict "needs_review" and explain why in uncertainties.
- confidence is a number between 0 and 1 that reflects how sure you are about the verdict.
- Be efficient: start with get_session and get_model_score; call more tools only if they can change the verdict.
"""

_S = {"type": "string"}
TOOLS: list[dict[str, Any]] = [
    {"name": "get_session", "description": "Facts about the alert session: location, network, device and amount signals.",
     "input_schema": {"type": "object", "properties": {"session_id": _S}, "required": ["session_id"], "additionalProperties": False}},
    {"name": "get_model_score", "description": "Fraud score from the trained model plus which baseline rules fired for the alert session.",
     "input_schema": {"type": "object", "properties": {"session_id": _S}, "required": ["session_id"], "additionalProperties": False}},
    {"name": "get_account_history", "description": "Summary of the account's sessions BEFORE the alert (devices, countries, amounts, VPN use).",
     "input_schema": {"type": "object", "properties": {"account_id": _S}, "required": ["account_id"], "additionalProperties": False}},
    {"name": "get_device_accounts", "description": "How many distinct accounts used the device in the 30 days before the alert.",
     "input_schema": {"type": "object", "properties": {"device_id": _S}, "required": ["device_id"], "additionalProperties": False}},
    {"name": "run_sql", "description": "Read-only SQLite SELECT over tables features, sessions, accounts, devices (max 50 rows). "
                                       "Labels and chargebacks are not available.",
     "input_schema": {"type": "object", "properties": {"query": _S}, "required": ["query"], "additionalProperties": False}},
    {"name": "submit_report", "description": "Submit the final investigation report. Call exactly once, at the end.",
     "strict": True,
     "input_schema": {
         "type": "object",
         "properties": {
             "verdict": {"type": "string", "enum": ["likely_fraud", "likely_legit", "needs_review"]},
             "confidence": {"type": "number"},
             "summary": {"type": "string"},
             "evidence": {"type": "array", "items": {
                 "type": "object",
                 "properties": {"fact_ids": {"type": "array", "items": _S}, "claim": _S},
                 "required": ["fact_ids", "claim"], "additionalProperties": False}},
             "uncertainties": {"type": "array", "items": _S},
             "recommended_action": _S,
         },
         "required": ["verdict", "confidence", "summary", "evidence", "uncertainties", "recommended_action"],
         "additionalProperties": False}},
]


class AnalystError(Exception):
    pass


class ClaudeAnalyst:
    def __init__(self, client=None, model: str = CLAUDE_MODEL, effort: str = CLAUDE_EFFORT,
                 max_turns: int = 8, timeout_s: float = 90.0):
        if client is None:
            import anthropic

            client = anthropic.Anthropic(timeout=timeout_s, max_retries=1)
        self.client = client
        self.model = model
        self.effort = effort
        self.max_turns = max_turns
        self.usage = {"input_tokens": 0, "output_tokens": 0, "turns": 0}

    def _create(self, messages):
        # Server-side fallback: if the model declines, the API retries on a fallback model.
        return self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM,
            tools=TOOLS,
            messages=messages,
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )

    def analyze(self, tb: Toolbox) -> dict[str, Any]:
        a = tb.alert
        messages: list[dict[str, Any]] = [{"role": "user", "content": (
            f"Investigate alert session {a['session_id']} (account {a['account_id']}, device {a['device_id']}). "
            "Decide likely_fraud / likely_legit / needs_review and call submit_report.")}]
        for _ in range(self.max_turns):
            t0 = time.perf_counter()
            resp = self._create(messages)
            self.usage["turns"] += 1
            self.usage["input_tokens"] += getattr(resp.usage, "input_tokens", 0) or 0
            self.usage["output_tokens"] += getattr(resp.usage, "output_tokens", 0) or 0
            self.usage.setdefault("api_ms", 0.0)
            self.usage["api_ms"] += (time.perf_counter() - t0) * 1000

            if resp.stop_reason == "refusal":
                raise AnalystError("model refused")
            if resp.stop_reason == "max_tokens":
                raise AnalystError("hit max_tokens")
            # Append the full content (thinking blocks included) unchanged.
            messages.append({"role": "assistant", "content": resp.content})
            tool_uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
            if not tool_uses:
                raise AnalystError("model stopped without submit_report")

            results, report = [], None
            for b in tool_uses:
                if b.name == "submit_report":
                    report = dict(b.input)
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": "received"})
                    continue
                out = tb.call(b.name, dict(b.input))
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": json.dumps(out, default=str), "is_error": "error" in out})
            if report is not None:
                report["session_id"] = a["session_id"]
                return report
            messages.append({"role": "user", "content": results})
        raise AnalystError(f"no report after {self.max_turns} turns")
