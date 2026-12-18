# FraudLens — AI-assisted fraud analysis for geolocation signals

A small, end-to-end prototype of the workflow a fraud-analysis team uses:
**data → quality checks → point-in-time features → detectors → LLM analyst with tools → evaluation**.
Everything runs locally on SQLite; the LLM part uses Claude and falls back to a deterministic
analyst when the API is unavailable.

> The data is synthetic (generated with a fixed seed): location checks with GPS, IP, VPN/proxy,
> device and amount signals, ~3% fraud across four patterns (location spoofing, device farms,
> account takeover, bonus abuse) plus legit "noise" (privacy-VPN users, travellers).

## What it shows

| Skill | Where |
|---|---|
| SQL for data prep and validation (CTEs, window functions, self-joins) | [`fraudlens/sql/`](fraudlens/sql) |
| Data quality checks that find injected problems, then a cleaning step | `quality_checks.sql`, `clean.sql`, `quality.py` |
| Point-in-time features (no future leakage), tested | `features.sql`, `tests/test_data_and_features.py` |
| Imbalanced classification, threshold tuned on validation, time-based split | `models.py`, `metrics.py` |
| Benchmark of quality **and** latency, with a rule baseline | `benchmark.py` → [`reports/benchmark.md`](reports/benchmark.md) |
| Leakage experiment with numbers | same report, "Leakage experiment" |
| LLM agent with tools (manual tool-use loop on the Claude Messages API) | `agent/claude_analyst.py`, `agent/tools.py` |
| Grounded output: fact ids + automatic check of every number in a claim | `agent/grounding.py` |
| Uncertainty: `needs_review` verdict, `confidence`, `uncertainties` list | report schema |
| Fallback: API error / refusal / ungrounded output → rule analyst | `agent/runner.py` |
| Traceable runs: every investigation writes a JSON trace (tool calls, facts, timing, tokens) | `traces/` |
| Analyst eval: coverage, precision, grounding rate, latency, cost per alert | `agent/eval_agent.py` → `reports/agent_eval_*.md` |
| Analyst feedback loop | `feedback.py` |
| Tests (30), including the Claude loop with a fake client | `tests/` |

## Quick start

```powershell
pip install -r requirements.txt
python -m fraudlens all            # generate -> check -> benchmark -> analyst eval (about 1 minute)
python -m pytest -q                # 30 tests
python -m fraudlens alerts         # top alerts from the test period
python -m fraudlens explain S0036586 --backend rule
```

Use Claude as the analyst (needs credentials: `ant auth login`, or set `ANTHROPIC_API_KEY`):

```powershell
python -m fraudlens explain S0036586 --backend claude
python -m fraudlens eval-agent --backend claude --n 60     # makes ~60 x 2-4 API calls, costs money
```

Analyst feedback:

```powershell
python -m fraudlens feedback S0036586 --label fraud --comment "confirmed spoofing app"
python -m fraudlens feedback-report
```

## Results (seed 7, 3,000 accounts, 40,872 clean sessions)

### Data quality (raw table)
| check | status | rows |
|---|---|---|
| duplicate_session_id | fixed by cleaning | 81 |
| null_gps_accuracy | fixed by cleaning (imputed + flagged) | 137 |
| proxy_score_out_of_range | fixed by cleaning (clipped) | 40 |
| negative_amount | fixed by cleaning (set to NULL) | 20 |
| invalid_coordinates / orphan rows / session before signup | pass | 0 |
| chargeback_known_only_later | **leakage risk** | 975 (100%) |

Note: the first version of the chargeback check reported 100.41%, because it joined to the raw table
*before* removing duplicates. A check that can exceed 100% is itself a bug, so there is now a test for it.

### Detectors (test = most recent 14 days; threshold picked on validation)
| model | precision | recall | F1 | false-positive rate | PR-AUC | alerts |
|---|---|---|---|---|---|---|
| rules (baseline) | 0.552 | 0.547 | 0.549 | 1.58% | 0.518 | 348 |
| logistic regression | 0.963 | 0.661 | 0.784 | 0.09% | 0.876 | 241 |
| gradient boosting | 0.894 | 0.746 | 0.814 | 0.31% | 0.874 | 293 |

Recall by pattern (gradient boosting): spoofer 0.89, device farm 0.96, bonus abuse 1.00 (only 14 cases),
**account takeover 0.30** — the weak spot. After a takeover the attacker keeps using the new
device in the new city, so only the first session looks like "impossible travel".
Next experiment: add a "distance from the account's usual location" feature.

### Leakage experiment (same gradient-boosting model)
| setup | F1 | PR-AUC |
|---|---|---|
| correct: time split, point-in-time features | **0.814** | **0.874** |
| + `has_chargeback` feature (known 5–40 days later) | 0.922 | 0.951 |
| random row split instead of time split | 0.874 | 0.939 |

Both leaky setups look better and both would disappoint in production.

### Analyst eval (60 fixed alerts: 30 above threshold, 30 in the gray zone; 32 truly fraud)
| metric | rule analyst |
|---|---|
| coverage (decided without a human) | 63.3% |
| accuracy on decided cases | 86.8% |
| precision of `likely_fraud` | 89.3% |
| fraud auto-caught | 78.1% |
| fraud wrongly called legit | 2 |
| grounded reports | 100% |
| latency p50 / p95 | 101 / 104 ms |
| cost per alert | $0 |

The Claude analyst has **not** been measured yet (no API key on the development machine).
Its loop, fallback and grounding are covered by tests with a fake client. The question
for the Claude run is: does it raise coverage on gray-zone alerts without lowering
precision, and is that worth its latency and cost per alert?

## Design notes

* **Why a manual tool loop instead of a hosted agent?** Every tool call must stay inside a read-only
  local database, be logged in a trace, and have a deterministic fallback. Owning the loop keeps it simple.
* **What the analyst cannot see:** the label columns (`is_fraud`, `fraud_pattern`) and chargebacks. The SQL tool
  rejects them by name *and* rejects any result that contains them (`SELECT *`). Otherwise the eval would be meaningless.
* **Grounding check:** each evidence item cites fact ids; every number in a claim must appear (±2%) in the cited
  facts, every number in the summary must appear in some fact. A report that fails goes to the rule analyst and
  the reason is recorded (`fallback_reason`).
* **Claude settings:** `claude-opus-5-5`, effort `low` (alert triage is a short task), server-side refusal
  fallback enabled. Change with `FRAUDLENS_CLAUDE_MODEL` / `FRAUDLENS_CLAUDE_EFFORT`.

## Limitations

* Synthetic data: the patterns are cleaner than real fraud, so absolute numbers are optimistic. The point is the
  method (honest split, baseline, leakage check), not the scores.
* `run_sql` is read-only but not point-in-time: the LLM could query sessions after the alert. For an honest LLM
  eval, the next step is to give it a view filtered to `ts < alert_ts`.
* The gray-zone sample is small (60 alerts); confidence intervals are wide.
* Feedback is stored but not yet used to retrain or adjust thresholds.

## Project layout

```
fraudlens/
  generate_data.py   synthetic dataset + injected dirty data
  sql/               quality_checks.sql, clean.sql, features.sql
  quality.py features.py rules.py metrics.py models.py benchmark.py feedback.py
  agent/             tools.py, grounding.py, rule_analyst.py, claude_analyst.py, runner.py, eval_agent.py
tests/               30 pytest tests
reports/             generated benchmark and eval reports
```
