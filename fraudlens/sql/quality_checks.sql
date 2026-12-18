-- Data quality checks on the RAW table. Each query returns: check_name, failing_rows, total_rows.
-- A check "fails" when failing_rows > 0. quality.py runs the statements one by one.

-- 1. Duplicate session ids (same event ingested twice)
SELECT 'duplicate_session_id' AS check_name,
       COALESCE(SUM(cnt - 1), 0) AS failing_rows,
       (SELECT COUNT(*) FROM sessions_raw) AS total_rows
FROM (SELECT session_id, COUNT(*) AS cnt FROM sessions_raw GROUP BY session_id HAVING COUNT(*) > 1);

-- 2. Missing GPS accuracy (sensor did not report)
SELECT 'null_gps_accuracy', COUNT(*), (SELECT COUNT(*) FROM sessions_raw)
FROM sessions_raw WHERE gps_accuracy_m IS NULL;

-- 3. proxy_score must be a probability in [0, 1]
SELECT 'proxy_score_out_of_range', COUNT(*), (SELECT COUNT(*) FROM sessions_raw)
FROM sessions_raw WHERE proxy_score < 0 OR proxy_score > 1;

-- 4. Amount cannot be negative
SELECT 'negative_amount', COUNT(*), (SELECT COUNT(*) FROM sessions_raw)
FROM sessions_raw WHERE amount < 0;

-- 5. Coordinates must be valid lat/lon
SELECT 'invalid_coordinates', COUNT(*), (SELECT COUNT(*) FROM sessions_raw)
FROM sessions_raw
WHERE gps_lat NOT BETWEEN -90 AND 90 OR gps_lon NOT BETWEEN -180 AND 180
   OR ip_lat NOT BETWEEN -90 AND 90 OR ip_lon NOT BETWEEN -180 AND 180;

-- 6. Referential integrity: every session points to a known account and device
SELECT 'orphan_account_or_device', COUNT(*), (SELECT COUNT(*) FROM sessions_raw)
FROM sessions_raw s
LEFT JOIN accounts a ON a.account_id = s.account_id
LEFT JOIN devices d ON d.device_id = s.device_id
WHERE a.account_id IS NULL OR d.device_id IS NULL;

-- 7. Session happens before the account was created (clock / join bug)
SELECT 'session_before_signup', COUNT(*), (SELECT COUNT(*) FROM sessions_raw)
FROM sessions_raw s JOIN accounts a ON a.account_id = s.account_id
WHERE s.ts < a.signup_ts;

-- 8. LEAKAGE WARNING: chargebacks are only known after the session.
--    Counts chargebacks reported after the session (i.e. NOT available at decision time).
SELECT 'chargeback_known_only_later', COUNT(*), (SELECT COUNT(*) FROM chargebacks)
FROM chargebacks c
JOIN (SELECT session_id, MIN(ts) AS ts FROM sessions_raw GROUP BY session_id) s  -- dedupe first!
  ON s.session_id = c.session_id
WHERE c.reported_ts > s.ts;
