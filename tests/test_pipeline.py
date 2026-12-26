"""Run:  python -m pytest"""
import numpy as np
import pandas as pd

from src import config, features
from src.preprocess import clean


def sample(n=150):
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    return pd.DataFrame({
        "crypto_name": "Bitcoin", "date": pd.date_range("2020-01-01", periods=n),
        "open": close, "high": close * (1 + rng.uniform(0.001, 0.05, n)),
        "low": close * (1 - rng.uniform(0.001, 0.05, n)), "close": close,
        "volume": rng.uniform(1e6, 2e6, n), "marketCap": 1e9})


def test_features_do_not_see_the_future():
    df = sample()
    cut = df["date"].iloc[99]
    changed = df.copy()
    changed.loc[changed.date > cut, ["open", "high", "low", "close", "volume"]] *= [3, 5, 1, 3, 9]
    a, b = features.build(df), features.build(changed)
    pd.testing.assert_frame_equal(a.loc[a.date <= cut, features.FEATURES],
                                  b.loc[b.date <= cut, features.FEATURES])


def test_target_is_the_next_seven_days():
    df = sample()
    f = features.build(df).set_index("date")
    day = df["date"].iloc[60]
    nxt = df.iloc[61:68]
    expected = np.sqrt(features.parkinson_var(nxt.high, nxt.low).mean())
    assert np.isclose(f.loc[day, "target"], expected)
    assert f["target"].tail(config.HORIZON - config.MIN_FUTURE + 1).isna().all()


def test_cleaning_removes_impossible_values():
    df = sample(5)
    df.loc[1, "low"] = 0
    df.loc[2, "high"] = df.loc[2, "close"] * 50
    df.loc[3, "marketCap"] = 0
    out = clean(df)
    assert np.isnan(out.loc[1, "low"]) and np.isnan(out.loc[2, "high"])
    assert np.isnan(out.loc[3, "marketCap"])
