# Analyst eval - backend `rule`

60 alerts from the test period (32 truly fraud): half above the model threshold, half in the gray zone.

| metric | value |
|---|---|
| coverage | 63.3% |
| accuracy_on_decided | 86.8% |
| fraud_precision | 89.3% |
| fraud_recall_auto | 78.1% |
| grounded_rate | 100.0% |
| fallback_rate | 0.0% |
| latency_p50_ms | 101.0 |
| latency_p95_ms | 104.4 |
| avg_tool_calls | 4.0 |
| cost_per_alert_usd | $0.0000 |
| missed_fraud_called_legit | 2 |
| fraud_sent_to_review | 5 |
| backends_used | {'rule': 60} |

coverage = share of alerts the analyst decided without a human; the rest go to `needs_review`.
