# Detector benchmark

Rows - train 23,852, val 6,803, test 10,217. Fraud rate - train 2.66%, val 3.18%, test 3.44%.

Threshold chosen on the validation set (best F1); all numbers below are on the held-out **future** test set.

| model | precision | recall | F1 | FPR | PR-AUC | ROC-AUC | alerts | batch ms / 1k rows | single p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| rules | 0.552 | 0.547 | 0.549 | 0.0158 | 0.518 | 0.896 | 348 | 0.49 | 7.48 |
| logreg | 0.963 | 0.661 | 0.784 | 0.0009 | 0.876 | 0.990 | 241 | 1.33 | 8.35 |
| gbm | 0.894 | 0.746 | 0.814 | 0.0031 | 0.874 | 0.986 | 293 | 14.83 | 14.27 |

## Recall by fraud pattern (test set)

| model | pattern | fraud sessions | recall |
|---|---|---|---|
| rules | account_takeover | 98 | 0.041 |
| rules | bonus_abuse | 14 | 0.357 |
| rules | device_farm | 90 | 0.667 |
| rules | spoofer | 149 | 0.826 |
| logreg | account_takeover | 98 | 0.214 |
| logreg | bonus_abuse | 14 | 0.786 |
| logreg | device_farm | 90 | 0.922 |
| logreg | spoofer | 149 | 0.785 |
| gbm | account_takeover | 98 | 0.296 |
| gbm | bonus_abuse | 14 | 1.000 |
| gbm | device_farm | 90 | 0.956 |
| gbm | spoofer | 149 | 0.893 |

## Leakage experiment (GBM)

| setup | precision | recall | F1 | PR-AUC | why |
|---|---|---|---|---|---|
| correct: time split, point-in-time features | 0.894 | 0.746 | 0.814 | 0.874 | what you can expect in production |
| leak 1: + has_chargeback feature | 0.949 | 0.897 | 0.922 | 0.951 | chargebacks arrive 5-40 days later; not available when deciding |
| leak 2: random row split | 0.881 | 0.866 | 0.874 | 0.939 | future rows of the same account/device in training |

Leaky setups look better on paper but cannot be reproduced in production. Only the first row is an honest estimate.
