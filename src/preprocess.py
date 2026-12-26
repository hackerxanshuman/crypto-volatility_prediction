"""Clean the raw price file.  Run:  python -m src.preprocess"""
import numpy as np
import pandas as pd

from . import config

PRICE = ["open", "high", "low", "close"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted, de-duplicated frame with impossible values set to NaN.

    Nothing is forward-filled: an invented price would create fake calm days.
    """
    df = df.drop(columns=[c for c in ("Unnamed: 0", "timestamp") if c in df]).copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(["crypto_name", "date"]).sort_values(["crypto_name", "date"])
    # Zero means "not reported" for these columns.
    for col in PRICE + ["volume", "marketCap"]:
        df.loc[df[col] <= 0, col] = np.nan
    # A wick 3x beyond both open and close is treated as a data error.
    # Real crashes survive, because open or close moves along with the low.
    top, bottom = df[["open", "close"]].max(axis=1), df[["open", "close"]].min(axis=1)
    df.loc[df["high"] > 3 * top, "high"] = np.nan
    df.loc[df["low"] < bottom / 3, "low"] = np.nan
    return df.reset_index(drop=True)


def main():
    raw = pd.read_csv(config.RAW)
    out = clean(raw)
    config.CLEAN.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.CLEAN, index=False)
    print(f"{len(raw):,} raw rows -> {len(out):,} clean rows")
    print("Missing values after cleaning:\n", out.isna().sum()[lambda s: s > 0])


if __name__ == "__main__":
    main()
