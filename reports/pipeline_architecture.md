# Pipeline Architecture

```mermaid
flowchart TD
  R[Raw CSV] --> C[Clean: invalid values to missing]
  C --> F[Calendar-day features per coin]
  F --> T[Target: volatility of days t+1 to t+7]
  T --> S{Split by date}
  S --> TR[Train to 2020]
  S --> V[Validation H1 2021]
  S --> TE[Test from July 2021]
  TR --> TU[Fit candidate settings]
  V --> TU
  TU --> RF[Refit best on train + validation]
  RF --> EV[Score once on test]
  TE --> EV
  RF --> M[(model.joblib)]
  M --> P[Forecast and level]
  P --> UI[Streamlit]
```

| Stage | Command | Output |
|---|---|---|
| Clean | `python -m src.preprocess` | `data/processed/clean.csv.gz` |
| EDA | `python -m src.eda` | `reports/EDA_report.md`, figures |
| Train | `python -m src.train` | model, metrics, figures |
| Predict | `python -m src.predict Bitcoin` | console forecast |
| App | `streamlit run app.py` | browser interface |

Features are computed when needed, using the same code for training and prediction.
