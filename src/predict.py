"""Forecast from the saved model.  Run:  python -m src.predict Bitcoin [YYYY-MM-DD]"""
import sys

import joblib
import pandas as pd

from . import config, features
from .train import predict


def load():
    """Return (model bundle, feature table)."""
    bundle = joblib.load(config.MODEL)
    clean = pd.read_csv(config.CLEAN, parse_dates=["date"])
    return bundle, features.build(clean)


def forecast(bundle, table, coin, date=None):
    """Forecast for `coin` using data up to `date` (latest usable day by default)."""
    rows = table[table["crypto_name"] == coin]
    if date is not None:
        rows = rows[rows["date"] <= pd.Timestamp(date)]
    if rows.empty:
        raise ValueError(f"Not enough history for {coin!r} (need about 30 days).")
    row = rows.tail(1)
    value = float(predict(bundle["model"], row)[0])
    low, high = bundle["levels"].get(coin, bundle["fallback"])
    level = "High" if value > high else "Low" if value <= low else "Medium"
    actual = row["target"].iloc[0]
    return {"coin": coin, "as_of": row["date"].iloc[0].date(), "forecast": value,
            "level": level, "last_7_days": float(row["vol_7"].iloc[0]),
            "actual": None if pd.isna(actual) else float(actual)}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for key, val in forecast(*load(), *sys.argv[1:3]).items():
        print(f"{key}: {val}")
