"""Feature engineering.

Every feature on date t uses data up to and including t.  The target uses only
t+1 ... t+7.  Windows are counted in calendar days, because the file has gaps.
"""
import numpy as np
import pandas as pd

from . import config

FEATURES = [
    "vol_1", "vol_7", "vol_14", "vol_30", "vol_90", "vol_ratio_7_30",
    "vol_std_30", "ret_1", "ret_7", "ret_std_14", "ret_std_30",
    "sma_ratio_7", "sma_ratio_30", "bb_width_20", "bb_position", "atr_14",
    "liquidity", "liquidity_ratio_7_30", "volume_change", "log_mcap",
    "log_volume", "market_vol_7", "btc_vol_7",
]


def parkinson_var(high, low):
    """Daily variance estimated from the high-low range (Parkinson, 1980)."""
    return np.log(high / low) ** 2 / (4 * np.log(2))


def _one_coin(g: pd.DataFrame) -> pd.DataFrame:
    """Features and target for a single coin."""
    observed = g.set_index("date")
    d = observed.reindex(pd.date_range(observed.index.min(), observed.index.max()))
    var = parkinson_var(d["high"], d["low"])
    daily = np.sqrt(var)
    f = pd.DataFrame(index=d.index)

    def vol(window, need):
        return np.sqrt(var.rolling(window, min_periods=need).mean())

    f["vol_1"] = daily
    f["vol_7"] = vol(7, config.MIN_WEEK)
    f["vol_14"] = vol(14, 10)
    f["vol_30"] = vol(30, config.MIN_MONTH)
    f["vol_90"] = vol(90, 45)
    f["vol_ratio_7_30"] = f["vol_7"] / (f["vol_30"] + config.EPS)
    f["vol_std_30"] = daily.rolling(30, min_periods=config.MIN_MONTH).std()

    close = d["close"]
    ret = np.log(close / close.shift(1))          # NaN across a gap
    f["ret_1"] = ret
    f["ret_7"] = np.log(close / close.shift(7))
    f["ret_std_14"] = ret.rolling(14, min_periods=8).std()
    f["ret_std_30"] = ret.rolling(30, min_periods=15).std()
    f["sma_ratio_7"] = close / close.rolling(7, min_periods=config.MIN_WEEK).mean() - 1
    f["sma_ratio_30"] = close / close.rolling(30, min_periods=config.MIN_MONTH).mean() - 1

    mid = close.rolling(20, min_periods=14).mean()
    std = close.rolling(20, min_periods=14).std()
    f["bb_width_20"] = 4 * std / mid
    f["bb_position"] = (close - mid) / (2 * std.replace(0, np.nan))

    prev = close.shift(1)
    true_range = pd.concat(
        [d["high"] - d["low"], (d["high"] - prev).abs(), (d["low"] - prev).abs()], axis=1
    ).max(axis=1, skipna=True).where(d["high"].notna() & d["low"].notna())
    f["atr_14"] = (true_range / close).rolling(14, min_periods=10).mean()

    liq = d["volume"] / d["marketCap"]
    f["liquidity"] = liq
    f["liquidity_ratio_7_30"] = (liq.rolling(7, min_periods=4).mean()
                                 / liq.rolling(30, min_periods=15).mean())
    logv = np.log(d["volume"])
    f["volume_change"] = logv - logv.rolling(30, min_periods=15).mean()
    f["log_mcap"] = np.log(d["marketCap"])
    f["log_volume"] = logv

    # Target: volatility over the next HORIZON days (never includes day t).
    future = var.rolling(config.HORIZON, min_periods=config.MIN_FUTURE).mean()
    f["target"] = np.sqrt(future.shift(-config.HORIZON))
    # Until the window has fully passed, the target is not known yet.
    f["close"] = close
    f = f.loc[observed.index]
    f.index.name = "date"
    return f.reset_index()


def build(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Feature table for all coins.  Rows with too little history are dropped;
    rows with an unknown target are kept so the app can forecast from them."""
    parts = []
    for name, g in clean_df.groupby("crypto_name", sort=True):
        parts.append(_one_coin(g).assign(crypto_name=name))
    f = pd.concat(parts, ignore_index=True)
    # Market-wide context from the same day only.
    f["market_vol_7"] = f.groupby("date")["vol_7"].transform("median")
    btc = f.loc[f["crypto_name"] == "Bitcoin"].set_index("date")["vol_7"]
    f["btc_vol_7"] = f["date"].map(btc)
    f = f.replace([np.inf, -np.inf], np.nan)
    return f.dropna(subset=["vol_7", "vol_30"]).reset_index(drop=True)
