"""Paths and settings shared by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "dataset.csv"
CLEAN = ROOT / "data" / "processed" / "clean.csv.gz"
MODEL = ROOT / "models" / "model.joblib"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

HORIZON = 7           # forecast the next 7 calendar days
MIN_FUTURE = 5        # observed days needed inside that window to build a target
MIN_WEEK, MIN_MONTH = 5, 20   # observed days needed in the past 7 / 30 days
VALID_START = "2021-01-01"
TEST_START = "2021-07-01"
EPS = 1e-4            # keeps log() finite for stablecoins
