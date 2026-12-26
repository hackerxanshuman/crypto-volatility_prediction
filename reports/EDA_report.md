# Exploratory Data Analysis

## Dataset
- 72,946 daily rows, 56 cryptocurrencies, 2013-05-05 to 2022-10-23
- Coins start on different dates; the newest has only 1 row(s).

## Summary statistics (after cleaning)
| column | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| open | 7.294e+04 | 870.2 | 5,232 | 8.287e-11 | 0.168 | 1.631 | 26.08 | 6.755e+04 |
| high | 7.294e+04 | 895.9 | 5,397 | 1.022e-10 | 0.1768 | 1.716 | 27.56 | 1.622e+05 |
| low | 7.294e+04 | 844.1 | 5,079 | 8.165e-11 | 0.1587 | 1.542 | 24.8 | 6.646e+04 |
| close | 7.295e+04 | 871.3 | 5,236 | 8.292e-11 | 0.1683 | 1.64 | 26.25 | 6.757e+04 |
| volume | 7.226e+04 | 2.229e+09 | 9.661e+09 | 0.01 | 8.986e+06 | 1.137e+08 | 6.832e+08 | 3.51e+11 |
| marketCap | 7.047e+04 | 1.527e+10 | 7.627e+10 | 1.525e+05 | 2.315e+08 | 1.399e+09 | 5.422e+09 | 1.275e+12 |

## Data quality
| Issue | Count | Treatment |
|---|---|---|
| Zero volume (raw) | 688 | set to missing |
| Zero market cap (raw) | 2,474 | set to missing |
| High price missing or implausible | 7 | set to missing |
| Low price missing or implausible | 3 | set to missing |

**Gaps in dates.** Coverage drops sharply over time. Bitcoin has 31 rows in January 2020, 22 in March 2022 and 4 in October 2022 (that last month ends on the 23rd). Windows are therefore measured in calendar days, and windows with too few observations are skipped.

![coverage](figures/data_coverage.png)

## Trends
![price](figures/price_trends.png)
![market volatility](figures/market_volatility.png)

## Distributions
![distribution](figures/volatility_distribution.png)

Volatility is strongly right-skewed, so the models predict its logarithm.

![by coin](figures/volatility_by_coin.png)

Most stable: Binance USD, Tether, Dai, USD Coin. Most volatile: Shiba Inu, THORChain, Filecoin, The Sandbox.

## Correlations
![correlation](figures/correlation.png)

Spearman correlation with next-7-day volatility:

| Feature | Correlation |
|---|---|
| vol_1 | 0.68 |
| vol_7 | 0.73 |
| vol_30 | 0.72 |
| atr_14 | 0.74 |
| liquidity | -0.01 |
| log_mcap | -0.05 |
