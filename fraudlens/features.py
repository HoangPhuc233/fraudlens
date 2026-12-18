"""Feature pipeline: SQL window features + a few numeric transforms in pandas."""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from .config import DAY, START_TS
from .db import read_sql_file

FEATURES = [
    "ip_gps_km", "speed_kmh", "vpn_flag", "proxy_score", "gps_accuracy_m", "mock_like_accuracy",
    "wifi_count", "is_emulator", "is_rooted", "accounts_on_device_7d", "new_device",
    "acct_sessions_24h", "acct_prior_sessions", "account_age_days", "amount", "amount_ratio", "kyc_level",
]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def build_features(con: sqlite3.Connection) -> pd.DataFrame:
    """Run features.sql, finish the math in pandas, store as table `features`."""
    con.executescript(read_sql_file("features.sql"))
    df = pd.read_sql("SELECT * FROM features_sql", con)
    df = add_derived(df)
    df.to_sql("features", con, index=False, if_exists="replace")
    con.execute("CREATE UNIQUE INDEX IF NOT EXISTS ix_features_id ON features(session_id)")
    con.commit()
    return df


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ip_gps_km"] = haversine_km(df.gps_lat, df.gps_lon, df.ip_lat, df.ip_lon).round(1)
    dist_prev = haversine_km(df.prev_lat, df.prev_lon, df.gps_lat, df.gps_lon)
    hours = (df.ts - df.prev_ts) / 3600.0
    # at least 6 minutes so two sessions a few seconds apart do not explode the speed
    speed = dist_prev / np.maximum(hours, 0.1)
    df["speed_kmh"] = speed.fillna(0.0).clip(upper=20_000).round(1)
    df["mock_like_accuracy"] = df.gps_accuracy_m.isin([1.0, 5.0]).astype(int)
    prior = df.acct_avg_amount_prior
    df["amount"] = df.amount.fillna(prior).fillna(0.0)
    df["amount_ratio"] = (df.amount / prior.where(prior > 0)).fillna(1.0).clip(upper=100).round(3)
    df["day"] = ((df.ts - START_TS) // DAY).astype(int)
    return df


def load_features(con: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM features ORDER BY ts", con)
