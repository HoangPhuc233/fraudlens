"""Rule-based baseline. Every ML or LLM approach must beat this to be worth its cost."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Rule:
    name: str
    weight: float
    description: str
    test: Callable[[pd.DataFrame], pd.Series]


RULES: list[Rule] = [
    Rule("ip_far_from_gps", 0.30, "IP location is more than 500 km from GPS", lambda d: d.ip_gps_km > 500),
    Rule("vpn_detected", 0.15, "VPN detected on the connection", lambda d: d.vpn_flag == 1),
    Rule("high_proxy_score", 0.15, "Proxy score above 0.7", lambda d: d.proxy_score > 0.7),
    Rule("mock_gps_accuracy", 0.20, "GPS accuracy is exactly 1 m or 5 m (typical of mock-location apps)",
         lambda d: d.mock_like_accuracy == 1),
    Rule("no_wifi_nearby", 0.10, "No Wi-Fi networks visible", lambda d: d.wifi_count == 0),
    Rule("emulator", 0.25, "Device is an emulator", lambda d: d.is_emulator == 1),
    Rule("shared_device", 0.30, "3+ accounts used this device in the last 7 days", lambda d: d.accounts_on_device_7d >= 3),
    Rule("impossible_travel", 0.35, "Moved faster than 900 km/h since the previous session", lambda d: d.speed_kmh > 900),
    Rule("new_device_big_amount", 0.20, "New device and amount 3x above account average",
         lambda d: (d.new_device == 1) & (d.amount_ratio > 3)),
    Rule("new_account_big_amount", 0.20, "Account younger than 3 days with amount above 150",
         lambda d: (d.account_age_days < 3) & (d.amount > 150)),
]


def rule_hits(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({r.name: r.test(df).astype(bool).values for r in RULES}, index=df.index)


def rule_score(df: pd.DataFrame) -> np.ndarray:
    hits = rule_hits(df)
    weights = np.array([r.weight for r in RULES])
    return np.clip(hits.values.astype(float) @ weights, 0, 1)


def triggered(row: pd.Series) -> list[Rule]:
    one = row.to_frame().T.infer_objects()
    hits = rule_hits(one).iloc[0]
    return [r for r in RULES if hits[r.name]]
