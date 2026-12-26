# Low-Level Design

## `src/config.py`
Paths, horizon (7), minimum observations, split dates.

## `src/preprocess.py`
`clean(df)`: drops the index and timestamp columns, removes duplicate (coin, date) rows, sorts, turns zeros into missing values, and removes a high above 3x max(open, close) or a low below min(open, close)/3. No forward filling.

## `src/features.py`
`build(df)` processes each coin on a full calendar index, then keeps only the observed days. Rows without a 7-day and 30-day volatility are dropped. `parkinson_var(high, low)` is the daily variance estimate.

| Feature | Meaning |
|---|---|
| vol_1, 7, 14, 30, 90 | Range volatility over that many days |
| vol_ratio_7_30, vol_std_30 | Short against long volatility; volatility of volatility |
| ret_1, ret_7, ret_std_14, ret_std_30 | Log returns and their spread |
| sma_ratio_7, 30 | Distance from the moving average |
| bb_width_20, bb_position | Bollinger Band width and position |
| atr_14 | Average True Range divided by close |
| liquidity, liquidity_ratio_7_30 | Volume / market cap and its recent change |
| volume_change, log_volume, log_mcap | Activity and size |
| market_vol_7, btc_vol_7 | Median coin volatility and Bitcoin volatility that day |

## `src/train.py`
- Log transform for skewed inputs and target; predictions are converted back and kept non-negative.
- Ridge: median imputation, missing indicators, standard scaling (fitted on training data only).
- Random Forest: median imputation. Gradient Boosting: handles missing values itself. Trees do not need scaling.
- Grids are in `candidates()`. Output: `models/model.joblib`, `reports/metrics.json`, `per_coin_metrics.csv`, figures.
- Low / Medium / High: each coin's terciles from before the test period (coins with under 180 rows use the pooled terciles).

## `src/predict.py`
`load()` returns the model bundle and feature table. `forecast(bundle, table, coin, date)` returns the forecast, level, past 7-day value and the actual value if known.

## `app.py`
Coin and date selectors, four metrics, volatility and price charts, and warnings for in-sample dates.

## Tests
No future leakage, correct target window, cleaning rules.
