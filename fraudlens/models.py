"""Train detectors on a time-based split and keep the scoring code in one place."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import TRAIN_END_DAY, VAL_END_DAY
from .features import FEATURES
from .metrics import best_f1_threshold
from .rules import rule_score


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Past -> train, middle -> validation (threshold tuning), most recent -> test."""
    train = df[df.day < TRAIN_END_DAY]
    val = df[(df.day >= TRAIN_END_DAY) & (df.day < VAL_END_DAY)]
    test = df[df.day >= VAL_END_DAY]
    return train, val, test


def make_logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))


def make_gbm(seed: int = 0):
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31, class_weight="balanced", random_state=seed
    )


@dataclass
class Detector:
    name: str
    model: object | None  # None for the rule baseline
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    threshold: float = 0.5

    def score(self, df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            return rule_score(df)
        return self.model.predict_proba(df[self.features].astype(float))[:, 1]


def fit_detectors(train: pd.DataFrame, val: pd.DataFrame, features: list[str] | None = None) -> dict[str, Detector]:
    feats = features or list(FEATURES)
    dets = {
        "rules": Detector("rules", None, feats),
        "logreg": Detector("logreg", make_logreg().fit(train[feats].astype(float), train.is_fraud), feats),
        "gbm": Detector("gbm", make_gbm().fit(train[feats].astype(float), train.is_fraud), feats),
    }
    for d in dets.values():
        d.threshold = best_f1_threshold(val.is_fraud, d.score(val))
    return dets


def save(dets: dict[str, Detector], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dets, path)


def load(path: Path) -> dict[str, Detector]:
    return joblib.load(path)
