"""Exploratory analysis: figures and reports/EDA_report.md.  Run: python -m src.eda"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config, features


def save(name):
    plt.tight_layout()
    plt.savefig(config.FIGURES / name, dpi=130)
    plt.close()


def md_table(df):
    """Small Markdown table writer (avoids an extra dependency)."""
    head = "| " + " | ".join([df.index.name or ""] + [str(c) for c in df.columns]) + " |"
    sep = "|" + "---|" * (len(df.columns) + 1)
    rows = ["| " + " | ".join([str(i)] + [f"{v:,.4g}" for v in r]) + " |"
            for i, r in zip(df.index, df.to_numpy())]
    return "\n".join([head, sep] + rows)


def main():
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    raw = pd.read_csv(config.RAW, parse_dates=["date"])
    df = pd.read_csv(config.CLEAN, parse_dates=["date"])
    f = features.build(df)
    majors = ["Bitcoin", "Ethereum", "Dogecoin", "XRP"]

    plt.figure(figsize=(10, 5))
    for c in majors:
        s = df[df.crypto_name == c].set_index("date")["close"]
        plt.plot(s, label=c)
    plt.yscale("log"); plt.legend(); plt.title("Closing price (log scale)")
    save("price_trends.png")

    plt.figure(figsize=(10, 5))
    med = f.groupby("date")["vol_7"].median().asfreq("D")
    plt.plot(med, lw=0.8)
    plt.title("Median 7-day volatility across coins")
    save("market_volatility.png")

    plt.figure(figsize=(9, 4))
    sns.histplot(np.log10(f["vol_1"].clip(lower=1e-5).dropna()), bins=80)
    plt.title("Daily range volatility, log10 scale (left hump: stablecoins)")
    save("volatility_distribution.png")

    by_coin = f.groupby("crypto_name")["vol_1"].median().sort_values()
    plt.figure(figsize=(9, 12))
    by_coin.plot.barh()
    plt.title("Median daily volatility by coin"); plt.ylabel("")
    save("volatility_by_coin.png")

    cols = ["target", "vol_1", "vol_7", "vol_30", "atr_14", "bb_width_20",
            "liquidity", "log_mcap", "log_volume", "market_vol_7"]
    plt.figure(figsize=(9, 8))
    sns.heatmap(f[cols].corr(method="spearman"), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Spearman correlation")
    save("correlation.png")

    cover = df[df.crypto_name == "Bitcoin"].set_index("date").resample("MS")["close"].size()
    plt.figure(figsize=(10, 3.5))
    plt.plot(cover.loc["2018":])
    plt.title("Bitcoin rows per month (gaps in the source file)")
    save("data_coverage.png")

    stats = df[["open", "high", "low", "close", "volume", "marketCap"]].describe().T
    stats.index.name = "column"
    missing = df.isna().sum()
    corr = f[["vol_1", "vol_7", "vol_30", "atr_14", "liquidity", "log_mcap"]].corrwith(
        f["target"], method="spearman")
    b = df[df.crypto_name == "Bitcoin"].date
    per_month = b.groupby(b.dt.to_period("M")).size()

    report = f"""# Exploratory Data Analysis

## Dataset
- {len(raw):,} daily rows, {raw.crypto_name.nunique()} cryptocurrencies, {raw.date.min():%Y-%m-%d} to {raw.date.max():%Y-%m-%d}
- Coins start on different dates; the newest has only {raw.groupby('crypto_name').size().min()} row(s).

## Summary statistics (after cleaning)
{md_table(stats)}

## Data quality
| Issue | Count | Treatment |
|---|---|---|
| Zero volume (raw) | {(raw.volume <= 0).sum():,} | set to missing |
| Zero market cap (raw) | {(raw.marketCap <= 0).sum():,} | set to missing |
| High price missing or implausible | {missing['high']:,} | set to missing |
| Low price missing or implausible | {missing['low']:,} | set to missing |

**Gaps in dates.** Coverage drops sharply over time. Bitcoin has {per_month['2020-01']} rows in January 2020, {per_month['2022-03']} in March 2022 and {per_month['2022-10']} in October 2022 (that last month ends on the 23rd). Windows are therefore measured in calendar days, and windows with too few observations are skipped.

![coverage](figures/data_coverage.png)

## Trends
![price](figures/price_trends.png)
![market volatility](figures/market_volatility.png)

## Distributions
![distribution](figures/volatility_distribution.png)

Volatility is strongly right-skewed, so the models predict its logarithm.

![by coin](figures/volatility_by_coin.png)

Most stable: {", ".join(by_coin.index[:4])}. Most volatile: {", ".join(by_coin.index[-4:][::-1])}.

## Correlations
![correlation](figures/correlation.png)

Spearman correlation with next-7-day volatility:

| Feature | Correlation |
|---|---|
""" + "\n".join(f"| {k} | {v:.2f} |" for k, v in corr.items()) + "\n"
    (config.REPORTS / "EDA_report.md").write_text(report)
    print(report[-900:]); print(by_coin.head(), by_coin.tail())


if __name__ == "__main__":
    main()
