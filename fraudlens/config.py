"""Paths and constants shared by every module."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SQL_DIR = Path(__file__).resolve().parent / "sql"

DATA_DIR = Path(os.environ.get("FRAUDLENS_DATA_DIR", ROOT / "data"))
DB_PATH = Path(os.environ.get("FRAUDLENS_DB", DATA_DIR / "fraudlens.db"))
MODEL_PATH = Path(os.environ.get("FRAUDLENS_MODEL", DATA_DIR / "models.joblib"))
REPORTS_DIR = ROOT / "reports"
TRACES_DIR = ROOT / "traces"

# Simulation window: 60 days starting 2026-09-01 00:00 UTC.
START_TS = 1_788_220_800
DAY = 86_400
N_DAYS = 60

# Time-based split (days since START_TS). Train on the past, test on the future.
TRAIN_END_DAY = 36
VAL_END_DAY = 46

# Claude settings for the LLM analyst.
CLAUDE_MODEL = os.environ.get("FRAUDLENS_CLAUDE_MODEL", "claude-opus-5-5")
CLAUDE_EFFORT = os.environ.get("FRAUDLENS_CLAUDE_EFFORT", "low")
# USD per 1M tokens (input, output) used for cost estimates in the eval.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
