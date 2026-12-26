# High-Level Design

## Purpose
Forecast 7-day volatility for about 50 cryptocurrencies from daily OHLC, volume and market cap, and show it in a local web app.

## Architecture
```mermaid
flowchart LR
  A[(dataset.csv)] --> B[Preprocessing]
  B --> C[(clean.csv.gz)]
  C --> D[EDA]
  C --> E[Feature engineering]
  E --> F[Training and tuning]
  F --> G[(model.joblib)]
  G --> H[Predict module]
  E --> H
  H --> I[Streamlit app]
```

## Components
| Component | Responsibility |
|---|---|
| Preprocessing | Types, ordering, invalid and missing values |
| Feature engineering | Leak-free indicators and target |
| EDA | Statistics and plots |
| Training | Baselines, three model families, tuning, evaluation |
| Predict / App | Load the model, forecast, show level and history |

## Key decisions
- One model for all coins, so that new coins borrow from the history of others.
- Time-based split, to match real forecasting.
- Local batch system: no database, server or live price feed.

## Non-goals
Price prediction, trading signals, real-time data.
