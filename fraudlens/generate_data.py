"""Generate a synthetic, imbalanced dataset of location-check sessions.

Each row in `sessions_raw` is one "location check" (like a login/deposit that must be
geolocated). Fraud patterns simulated:

* spoofer          - fake GPS inside an allowed city, real IP far away, VPN, "perfect" GPS accuracy
* device_farm      - many accounts on the same emulator devices
* account_takeover - normal history, then a new device in a far city with big amounts
* bonus_abuse      - brand-new accounts sharing devices, large deposits in the first days

Legit noise that causes false positives: privacy-VPN users and travellers.
Dirty data is injected on purpose (duplicates, NULLs, out-of-range values) so the
quality checks have something to find.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DAY, N_DAYS, START_TS

CITIES = [
    # name, lat, lon, country
    ("Ho Chi Minh City", 10.776, 106.700, "VN"),
    ("Hanoi", 21.028, 105.834, "VN"),
    ("Singapore", 1.352, 103.820, "SG"),
    ("Toronto", 43.653, -79.383, "CA"),
    ("Newark NJ", 40.736, -74.172, "US"),
    ("Philadelphia", 39.953, -75.165, "US"),
    ("London", 51.507, -0.128, "GB"),
    ("Frankfurt", 50.110, 8.682, "DE"),
    ("Sydney", -33.869, 151.209, "AU"),
    ("Sao Paulo", -23.551, -46.633, "BR"),
]

FRAUD_SHARE = {"spoofer": 0.011, "device_farm": 0.008, "account_takeover": 0.012, "bonus_abuse": 0.012}


def _city(rng: np.random.Generator, exclude: int | None = None) -> int:
    while True:
        c = int(rng.integers(len(CITIES)))
        if c != exclude:
            return c


def generate(n_accounts: int = 3000, seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    accounts, devices, sessions = [], [], []
    device_seq = 0

    def new_device(emulator: float = 0.01, rooted: float = 0.03) -> str:
        nonlocal device_seq
        device_seq += 1
        did = f"D{device_seq:06d}"
        devices.append(
            {
                "device_id": did,
                "os": rng.choice(["android", "ios", "windows", "macos"], p=[0.45, 0.35, 0.12, 0.08]),
                "is_emulator": int(rng.random() < emulator),
                "is_rooted": int(rng.random() < rooted),
            }
        )
        return did

    # Shared device pools for organised fraud.
    farm_pool = [new_device(emulator=0.85, rooted=0.6) for _ in range(max(3, n_accounts // 250))]
    bonus_pool = [new_device(emulator=0.3, rooted=0.4) for _ in range(max(3, n_accounts // 200))]

    kinds = list(FRAUD_SHARE)
    probs = np.array(list(FRAUD_SHARE.values()))
    for i in range(n_accounts):
        acc_id = f"A{i:06d}"
        r = rng.random()
        cum = np.cumsum(probs)
        kind = "legit"
        for k, c in zip(kinds, cum):
            if r < c:
                kind = k
                break
        legit_style = "normal"
        if kind == "legit":
            u = rng.random()
            legit_style = "privacy_vpn" if u < 0.08 else ("traveller" if u < 0.14 else "normal")

        home = _city(rng)
        if kind == "bonus_abuse":
            signup = START_TS + int(rng.uniform(0, N_DAYS - 3) * DAY)
        else:
            # Most accounts existed before the window; ~10% sign up during it.
            if rng.random() < 0.10:
                signup = START_TS + int(rng.uniform(0, N_DAYS - 5) * DAY)
            else:
                signup = START_TS - int(rng.uniform(1, 400) * DAY)
        accounts.append(
            {"account_id": acc_id, "signup_ts": signup, "home_country": CITIES[home][3],
             "kyc_level": int(rng.choice([0, 1, 2], p=[0.2, 0.5, 0.3]))}
        )

        if kind == "device_farm":
            own_devices = list(rng.choice(farm_pool, size=2, replace=False))
        elif kind == "bonus_abuse":
            own_devices = list(rng.choice(bonus_pool, size=1))
        else:
            own_devices = [new_device() for _ in range(1 + int(rng.random() < 0.3))]

        first = max(signup, START_TS)
        span_days = (START_TS + N_DAYS * DAY - first) / DAY
        if span_days <= 0.5:
            continue
        n_sess = max(1, int(rng.poisson(14 if kind != "bonus_abuse" else 6) * min(1.0, span_days / N_DAYS + 0.2)))
        if kind == "bonus_abuse":
            ts_list = np.sort(first + rng.uniform(0, min(4, span_days), n_sess) * DAY).astype(int)
        else:
            ts_list = np.sort(first + rng.uniform(0, span_days, n_sess) * DAY).astype(int)
        takeover_at = ts_list[int(len(ts_list) * rng.uniform(0.5, 0.85))] if kind == "account_takeover" and len(ts_list) > 2 else None
        ato_city = _city(rng, exclude=home)
        ato_device = new_device(emulator=0.1, rooted=0.3) if takeover_at is not None else None
        travel_city = _city(rng, exclude=home)

        for ts in ts_list:
            gps_city = home
            ip_city = home
            vpn_used = False
            mock_gps = False
            device = own_devices[int(rng.integers(len(own_devices)))]
            amount = float(np.round(rng.lognormal(3.6, 0.8), 2))
            pattern = "none"

            if legit_style == "privacy_vpn" and rng.random() < 0.6:
                vpn_used, ip_city = True, _city(rng, exclude=home)
            if legit_style == "traveller" and rng.random() < 0.3:
                gps_city = ip_city = travel_city

            if kind == "spoofer" and rng.random() < 0.9:
                pattern = "spoofer"
                ip_city = _city(rng, exclude=home)
                vpn_used = rng.random() < 0.7
                mock_gps = rng.random() < 0.75
                amount = float(np.round(rng.lognormal(4.3, 0.9), 2))
            elif kind == "device_farm":
                pattern = "device_farm"
                mock_gps = rng.random() < 0.4
                vpn_used = rng.random() < 0.3
                if vpn_used:
                    ip_city = _city(rng, exclude=home)
            elif kind == "account_takeover" and takeover_at is not None and ts >= takeover_at:
                pattern = "account_takeover"
                device = ato_device
                gps_city = ip_city = ato_city
                vpn_used = rng.random() < 0.4
                amount = float(np.round(rng.lognormal(5.5, 0.6), 2))
            elif kind == "bonus_abuse":
                pattern = "bonus_abuse"
                amount = float(np.round(rng.lognormal(5.3, 0.5), 2))
                vpn_used = rng.random() < 0.5
                if vpn_used:
                    ip_city = _city(rng, exclude=home)

            g = CITIES[gps_city]
            ip = CITIES[ip_city]
            gps_lat = g[1] + rng.normal(0, 0.05)
            gps_lon = g[2] + rng.normal(0, 0.05)
            ip_lat = ip[1] + rng.normal(0, 0.15)
            ip_lon = ip[2] + rng.normal(0, 0.15)
            vpn_detected = int(vpn_used and rng.random() < 0.8)  # detection is imperfect
            proxy_score = float(np.clip(rng.beta(6, 3) if vpn_used else rng.beta(1.2, 10), 0, 1))
            if mock_gps:
                acc = float(rng.choice([1.0, 5.0]))
                wifi = int(rng.random() < 0.2) * int(rng.integers(1, 3))
            else:
                acc = float(np.round(rng.lognormal(3.0, 0.6), 1))
                wifi = int(rng.poisson(6))
            sessions.append(
                {
                    "account_id": acc_id, "device_id": device, "ts": int(ts),
                    "gps_lat": round(gps_lat, 5), "gps_lon": round(gps_lon, 5),
                    "ip_lat": round(ip_lat, 4), "ip_lon": round(ip_lon, 4),
                    "ip_country": ip[3], "vpn_flag": vpn_detected, "proxy_score": round(proxy_score, 3),
                    "gps_accuracy_m": acc, "wifi_count": wifi, "amount": amount,
                    "is_fraud": int(pattern != "none"), "fraud_pattern": pattern,
                }
            )

    s = pd.DataFrame(sessions).sort_values("ts").reset_index(drop=True)
    s.insert(0, "session_id", [f"S{i:07d}" for i in range(len(s))])

    # Chargebacks are reported 5-40 days AFTER the session -> a classic leakage source.
    fraud_idx = s.index[(s.is_fraud == 1) & (rng.random(len(s)) < 0.7)]
    friendly_idx = s.index[(s.is_fraud == 0) & (rng.random(len(s)) < 0.003)]
    cb_idx = np.concatenate([fraud_idx, friendly_idx])
    chargebacks = pd.DataFrame(
        {"session_id": s.loc[cb_idx, "session_id"].values,
         "reported_ts": (s.loc[cb_idx, "ts"].values + rng.uniform(5, 40, len(cb_idx)) * DAY).astype(int)}
    )

    s = _inject_dirty_data(s, rng)
    return {"accounts": pd.DataFrame(accounts), "devices": pd.DataFrame(devices),
            "sessions_raw": s, "chargebacks": chargebacks}


def _inject_dirty_data(s: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Real pipelines are messy; make the quality checks earn their keep."""
    s = s.copy()
    n = len(s)
    s.loc[rng.choice(n, size=max(1, n // 300), replace=False), "gps_accuracy_m"] = np.nan
    s.loc[rng.choice(n, size=max(1, n // 1000), replace=False), "proxy_score"] = 1.7  # out of range
    s.loc[rng.choice(n, size=max(1, n // 2000), replace=False), "amount"] = -1.0       # negative amount
    dups = s.sample(n=max(1, n // 500), random_state=int(rng.integers(1_000_000)))
    return pd.concat([s, dups]).sort_values("ts").reset_index(drop=True)


def write_sqlite(tables: dict[str, pd.DataFrame], db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    with sqlite3.connect(db_path) as con:
        for name, df in tables.items():
            df.to_sql(name, con, index=False)
        con.execute("CREATE INDEX ix_raw_session ON sessions_raw(session_id)")
