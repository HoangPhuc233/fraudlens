import math

import numpy as np

from fraudlens import features
from fraudlens.config import TRAIN_END_DAY, VAL_END_DAY
from fraudlens.db import connect
from fraudlens.metrics import best_f1_threshold, classification_report, confusion
from fraudlens.models import time_split


def test_confusion_and_report_by_hand():
    y = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    s = [0.9, 0.8, 0.2, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    assert confusion(y, np.array(s) >= 0.5) == {"tp": 2, "fp": 1, "fn": 1, "tn": 6}
    r = classification_report(y, s, 0.5)
    assert math.isclose(r["precision"], 2 / 3)
    assert math.isclose(r["recall"], 2 / 3)
    assert math.isclose(r["fpr"], 1 / 7)
    assert math.isclose(r["alert_rate"], 0.3)


def test_accuracy_trap():
    """Predicting 'never fraud' has high accuracy but zero recall - why we don't use accuracy."""
    y = [1] * 2 + [0] * 98
    r = classification_report(y, [0.0] * 100, 0.5)
    assert r["recall"] == 0 and (r["tn"] / 100) == 0.98


def test_best_threshold_separates_perfect_scores():
    y = [0] * 90 + [1] * 10
    s = list(np.linspace(0, 0.4, 90)) + [0.9] * 10
    t = best_f1_threshold(y, s)
    assert classification_report(y, s, t)["f1"] == 1.0


def test_time_split_has_no_overlap(small_db):
    df = features.load_features(connect(small_db))
    tr, va, te = time_split(df)
    assert tr.day.max() < TRAIN_END_DAY <= va.day.min()
    assert va.day.max() < VAL_END_DAY <= te.day.min()
    assert tr.ts.max() < va.ts.min() and va.ts.max() < te.ts.min()


def test_models_beat_rule_baseline_on_pr_auc(small_db, detectors):
    df = features.load_features(connect(small_db))
    _, _, te = time_split(df)
    pr = {n: classification_report(te.is_fraud, d.score(te), d.threshold)["pr_auc"] for n, d in detectors.items()}
    assert pr["gbm"] > pr["rules"]
