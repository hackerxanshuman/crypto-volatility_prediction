# Cryptocurrency Volatility Prediction

Forecasts the next 7 days of price volatility for cryptocurrencies from daily OHLC, volume and market cap data.

**Test result:** GradientBoosting, MAE 0.0158, RMSE 0.0265, R² 0.31. MAE is 16% lower than repeating the last 7 days. See limitations in the [final report](reports/final_report.md).

[Live Demo](https://crypto-volatilityprediction-hism8jet7wcfegrkygkhz6.streamlit.app)

## Project structure
```
├── app.py              Streamlit app
├── data/               raw and cleaned data
├── models/             saved model
├── notebooks/          exploration, features, modelling
├── reports/            EDA, design documents, final report, figures
├── src/                cleaning, features, training, prediction
└── tests/              leakage and cleaning checks
```

## Run it
Needs Python 3.11 or newer.
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.preprocess
python -m src.eda
python -m src.train              # takes a few minutes
streamlit run app.py
```
Run `python -m pytest` for the tests.

To open the notebooks: `pip install jupyter`, then `jupyter notebook notebooks/`.

## Documents
- [EDA report](reports/EDA_report.md)
- [High-level design](reports/HLD.md)
- [Low-level design](reports/LLD.md)
- [Pipeline architecture](reports/pipeline_architecture.md)
- [Final report](reports/final_report.md)
