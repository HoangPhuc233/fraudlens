import numpy as np
import pandas as pd

from fraudlens import features, quality
from fraudlens.db import connect
from fraudlens.generate_data import generate


def test_generation_is_reproducible_and_imbalanced():
    a = generate(n_accounts=200, seed=11)["sessions_raw"]
    b = generate(n_accounts=200, seed=11)["sessions_raw"]
    pd.testing.assert_frame_equal(a, b)
    assert 0.005 < a.is_fraud.mean() < 0.15


def test_quality_checks_find_injected_problems(small_db):
    results = {r.name: r for r in quality.run_checks(connect(small_db))}
    for name in ("duplicate_session_id", "null_gps_accuracy", "proxy_score_out_of_range", "negative_amount"):
        assert results[name].failing > 0 and results[name].status == "FIXED_BY_CLEANING"
    assert results["orphan_account_or_device"].status == "PASS"
    assert results["chargeback_known_only_later"].status == "LEAKAGE_RISK"
    # dedup must be counted correctly: never more chargebacks than exist
    assert results["chargeback_known_only_later"].failing <= results["chargeback_known_only_later"].total


def test_clean_table_fixes_problems(small_db):
    con = connect(small_db)
    assert con.execute("SELECT COUNT(*) - COUNT(DISTINCT session_id) FROM sessions").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM sessions WHERE proxy_score > 1 OR proxy_score < 0").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM sessions WHERE amount < 0").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM sessions WHERE gps_accuracy_m IS NULL").fetchone()[0] == 0


def test_features_are_point_in_time(db_copy):
    """Deleting the future must not change features of the past (no future leakage)."""
    con = connect(db_copy)
    full = features.load_features(con).set_index("session_id")
    cutoff = int(full.ts.quantile(0.6))
    con.execute("DELETE FROM sessions WHERE ts > ?", (cutoff,))
    con.commit()
    past = features.build_features(con).set_index("session_id")
    common = past.index
    cols = [c for c in features.FEATURES]
    np.testing.assert_allclose(past.loc[common, cols].astype(float).values,
                               full.loc[common, cols].astype(float).values, rtol=1e-9, atol=1e-9)


def test_haversine_known_distance():
    # Hanoi -> Ho Chi Minh City is about 1,140 km
    d = features.haversine_km(21.028, 105.834, 10.776, 106.700)
    assert 1100 < d < 1180
