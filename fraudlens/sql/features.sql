-- Point-in-time features: every value uses ONLY data at or before the session's own ts.
-- This is what prevents "future" leakage. Distance/speed math is finished in pandas.
DROP TABLE IF EXISTS features_sql;

CREATE TABLE features_sql AS
WITH ordered AS (
    SELECT
        s.*,
        -- previous session of the same account (for impossible-travel speed)
        LAG(ts)      OVER w_acc AS prev_ts,
        LAG(gps_lat) OVER w_acc AS prev_lat,
        LAG(gps_lon) OVER w_acc AS prev_lon,
        -- how many sessions this account had in the 24h BEFORE this one
        COUNT(*) OVER (PARTITION BY account_id ORDER BY ts
                       RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING) AS acct_sessions_24h,
        -- history before this session (expanding window that excludes the current row)
        COUNT(*)    OVER (PARTITION BY account_id ORDER BY ts
                          ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS acct_prior_sessions,
        AVG(amount) OVER (PARTITION BY account_id ORDER BY ts
                          ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS acct_avg_amount_prior,
        -- first time this account is seen on this device?
        ROW_NUMBER() OVER (PARTITION BY account_id, device_id ORDER BY ts) AS nth_on_device
    FROM sessions s
    WINDOW w_acc AS (PARTITION BY account_id ORDER BY ts)
),
device_sharing AS (
    -- distinct accounts that used the same device in the 7 days up to this session
    SELECT s.session_id, COUNT(DISTINCT p.account_id) AS accounts_on_device_7d
    FROM sessions s
    JOIN sessions p
      ON p.device_id = s.device_id
     AND p.ts BETWEEN s.ts - 604800 AND s.ts
    GROUP BY s.session_id
)
SELECT
    o.session_id, o.account_id, o.device_id, o.ts,
    o.amount, o.vpn_flag, o.proxy_score, o.gps_accuracy_m, o.gps_accuracy_imputed, o.wifi_count,
    o.gps_lat, o.gps_lon, o.ip_lat, o.ip_lon, o.ip_country,
    o.prev_ts, o.prev_lat, o.prev_lon,
    o.acct_sessions_24h, o.acct_prior_sessions, o.acct_avg_amount_prior,
    CASE WHEN o.nth_on_device = 1 AND o.acct_prior_sessions > 0 THEN 1 ELSE 0 END AS new_device,
    (o.ts - a.signup_ts) / 86400.0 AS account_age_days,
    a.kyc_level,
    d.is_emulator, d.is_rooted,
    ds.accounts_on_device_7d,
    o.is_fraud
FROM ordered o
JOIN accounts a       ON a.account_id = o.account_id
JOIN devices d        ON d.device_id = o.device_id
JOIN device_sharing ds ON ds.session_id = o.session_id;

CREATE UNIQUE INDEX ix_features_sql_id ON features_sql(session_id);
