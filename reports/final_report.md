# Final Report: Cryptocurrency Volatility Prediction

## Goal
Predict how volatile each coin will be over the next 7 days, so that risk can be adjusted in advance.

## Method
**Target.** The daily range estimator (Parkinson) is `ln(high/low)^2 / (4 ln 2)`. The target is the square root of its mean over days t+1 to t+7, with at least 5 of those days observed. It works with gaps in the data because it does not need consecutive closing prices.

**Data split (by date, never random).**
| Set | Period | Rows |
|---|---|---|
| Train | start to late December 2020 | 47,697 |
| Validation | January to June 2021 | 8,148 |
| Test | 2021-07-01 to 2022-03-24 | 9,632 |

Rows whose target window crosses a boundary are removed. Settings and the model type are chosen on validation RMSE. The tuned models are then refit on train plus validation and scored on the test set.

## Results
| Model | Val RMSE | Val MAE | Val R² | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|---|---|
| Baseline: last 7 days | 0.0576 | 0.0354 | 0.047 | 0.0322 | 0.0188 | -0.014 |
| Baseline: last 30 days | 0.0575 | 0.0383 | 0.053 | 0.0289 | 0.0181 | 0.182 |
| Ridge | 0.0596 | 0.0291 | -0.019 | 0.0262 | 0.0159 | 0.324 |
| RandomForest | 0.0502 | 0.0285 | 0.277 | 0.0258 | 0.0151 | 0.345 |
| GradientBoosting (selected) | 0.0494 | 0.0285 | 0.301 | 0.0265 | 0.0158 | 0.311 |

Errors are in daily volatility units (0.01 = one percentage point).

**Selected: GradientBoosting** with `{'learning_rate': 0.03, 'max_leaf_nodes': 31, 'max_iter': 300}`.

- Compared with "same as the last 7 days", test MAE is 16% lower and RMSE 18% lower.
- Compared with the stronger "last 30 days" baseline, test MAE is 12% lower.
- Random Forest scored slightly better on the test set. The choice was not changed, because picking a model by its test score would make that score optimistic. The two are close.
- High-volatility days (top third of each coin's own history): precision 0.52, recall 0.45. High days were 22% of the test set, so a random flag would have precision of about 0.22.

![actual vs predicted](figures/actual_vs_predicted.png)
![forecasts](figures/test_forecasts.png)
![importance](figures/feature_importance.png)

## Key insights
1. Volatility clusters: recent daily range and ATR are the most important inputs.
2. Liquidity (volume / market cap) and coin size have little direct correlation with future volatility.
3. The model has a lower MAE than the 7-day baseline on 46 of 53 coins.
4. Stablecoins are far calmer than the rest.

## Limitations
- **R² is modest.** The pooled test R² is 0.31, and part of it comes from telling calm coins apart from wild ones. The median R² within a single coin is -0.19, which means that for a typical coin the model does not explain its ups and downs better than that coin's test-period average would (an average not known in advance).
- **Large coins are not an exception.** On Bitcoin, MAE is 0.0089 against 0.0082 for the 7-day baseline, so the model is slightly worse there.
- **Sudden shocks are missed.** The forecast plots show it reacting after a spike rather than before it. Price and volume history carry no news.
- **Sparse recent data.** Coverage falls in 2022, so the test set ends in March 2022. The May 2022 Terra collapse is not evaluated.
- One validation and one test period; other market regimes may give different numbers.

## Next steps
Get a complete daily dataset, try GARCH or HAR models per coin, use walk-forward retraining, and add news or sentiment inputs.

This is a study project and not financial advice.
