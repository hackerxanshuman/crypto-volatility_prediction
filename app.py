"""Local web app.  Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from src import config
from src.predict import forecast, load

st.set_page_config(page_title="Crypto Volatility Forecast", layout="wide")
st.title("Crypto Volatility Forecast")
st.caption("Predicts average daily price-range volatility over the next 7 days. "
           "A study project, not trading advice.")

if not config.MODEL.exists():
    st.error("No model found. Run: python -m src.preprocess && python -m src.train")
    st.stop()

bundle, table = st.cache_resource(load)()
coins = sorted(table["crypto_name"].unique())
coin = st.sidebar.selectbox("Coin", coins, index=coins.index("Bitcoin"))
rows = table[table["crypto_name"] == coin]
first, last = rows["date"].min().date(), rows["date"].max().date()
date = st.sidebar.date_input("Use data up to", value=last, min_value=first, max_value=last,
                             key=f"date_{coin}")

r = forecast(bundle, table, coin, date)
a, b, c, d = st.columns(4)
a.metric("Forecast, next 7 days", f"{r['forecast']:.2%}")
b.metric("Level for this coin", r["level"])
c.metric("Past 7 days", f"{r['last_7_days']:.2%}")
d.metric("What actually happened", "not available" if r["actual"] is None else f"{r['actual']:.2%}")
st.write(f"Data up to **{r['as_of']}**. The model's average error on the test period "
         f"was {bundle['test_mae']:.2%} points.")
if r["as_of"] < date:
    st.warning("The chosen date lacks enough recent data, so the nearest earlier usable day is shown.")
if pd.Timestamp(r["as_of"]) < pd.Timestamp(config.TEST_START):
    st.info("This date is inside the training or validation period, "
            "so accuracy here looks better than it would on new data.")

history = rows[rows["date"] <= pd.Timestamp(r["as_of"])].tail(180).set_index("date")
st.subheader("Recent volatility")
st.line_chart(history[["vol_7", "vol_30"]].rename(columns={"vol_7": "7-day", "vol_30": "30-day"}))
st.subheader("Closing price")
st.line_chart(history[["close"]])
