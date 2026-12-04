import os
import pandas as pd
import yfinance as yf
import numpy as np

DATA_FOlDER = os.path.join("data", "clean")
COM_COLS = ["gold", "wti", "copper"]
CURY_COLS = ["aud", "cad", "zar", "jpy", "eur", "dxy"]
MARKET_COLS = COM_COLS + CURY_COLS
DATE_COL = "Date"

m_path = os.path.join(DATA_FOlDER, "master_market_data.csv")
m_df = pd.read_csv(m_path)
m_df[DATE_COL] = pd.to_datetime(m_df[DATE_COL], format="%Y-%m-%d")


rets_df = pd.DataFrame({DATE_COL: m_df[DATE_COL]})
for COL in MARKET_COLS:
    rets_df[COL] = np.log(m_df[COL] / m_df[COL].shift(1))

cum_ret_df = pd.DataFrame({DATE_COL: m_df[DATE_COL]})
for COL in MARKET_COLS:
    cum_ret_df[COL] = np.exp(rets_df[COL].cumsum()) - 1.0

vol_df = pd.DataFrame({DATE_COL: m_df[DATE_COL]})
for window, min_p in ((30,25), (60,50)):
    for COL in MARKET_COLS:
        vol_df[f"{COL}_vol_{window}d"] = rets_df[COL].rolling(window=window).std()

# 4. saving results  to data/clean/
returns_out = rets_df.copy()
returns_out[DATE_COL] = returns_out[DATE_COL].dt.strftime("%Y-%m-%d")
returns_out.to_csv("data/clean/market_returns.csv", index=False)

cum_ret_out = cum_ret_df.copy()
cum_ret_out[DATE_COL] = cum_ret_out[DATE_COL].dt.strftime("%Y-%m-%d")
cum_ret_out.to_csv("data/clean/market_cumulative_returns.csv", index=False)

vol_out = vol_df.copy()
vol_out[DATE_COL] = vol_out[DATE_COL].dt.strftime("%Y-%m-%d")
vol_out.to_csv("data/clean/market_volatility.csv", index=False)