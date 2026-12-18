-- Build the clean `sessions` table from `sessions_raw`.
-- Rules (each one matches a quality check):
--   * duplicates      -> keep the first ingested copy (lowest rowid)
--   * NULL accuracy   -> keep the row, impute with the median-ish typical value 20 m and flag it
--   * proxy_score     -> clip to [0, 1]
--   * negative amount -> set to NULL (unknown) instead of guessing
DROP TABLE IF EXISTS sessions;

CREATE TABLE sessions AS
WITH first_copy AS (
    SELECT MIN(rowid) AS rid FROM sessions_raw GROUP BY session_id
)
SELECT
    r.session_id,
    r.account_id,
    r.device_id,
    r.ts,
    r.gps_lat, r.gps_lon, r.ip_lat, r.ip_lon, r.ip_country,
    r.vpn_flag,
    MIN(MAX(r.proxy_score, 0.0), 1.0)                     AS proxy_score,
    COALESCE(r.gps_accuracy_m, 20.0)                      AS gps_accuracy_m,
    CASE WHEN r.gps_accuracy_m IS NULL THEN 1 ELSE 0 END  AS gps_accuracy_imputed,
    r.wifi_count,
    CASE WHEN r.amount < 0 THEN NULL ELSE r.amount END    AS amount,
    r.is_fraud,
    r.fraud_pattern
FROM sessions_raw r
JOIN first_copy f ON f.rid = r.rowid;

CREATE UNIQUE INDEX ix_sessions_id ON sessions(session_id);
CREATE INDEX ix_sessions_account_ts ON sessions(account_id, ts);
CREATE INDEX ix_sessions_device_ts ON sessions(device_id, ts);
