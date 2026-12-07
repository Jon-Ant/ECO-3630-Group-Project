import os
import numpy as np
import pandas as pd

DATA_FOLDER = os.path.join("data", "clean")
COM_COLS = ["gold", "wti", "copper"]
CURY_COLS = ["aud", "cad", "zar", "jpy", "eur", "dxy"]
MARKET_COLS = COM_COLS + CURY_COLS
DATE_COL = "Date"

m_path = os.path.join(DATA_FOLDER, "master_market_data.csv")
m_df = pd.read_csv(m_path)
m_df[DATE_COL] = pd.to_datetime(m_df[DATE_COL], format="%Y-%m-%d")
m_df = m_df.sort_values(DATE_COL).reset_index(drop = True)

'''
Log returns can be additive over time. We mark Mkt. holiday gaps as NaN rather than
forward filling prices so we do not inject artificial 0% return days that can 
cause downward bias volatility.
'''

rets_df = pd.DataFrame({DATE_COL: m_df[DATE_COL]})
for COL in MARKET_COLS:
    rets_df[COL] = np.log(m_df[COL] / m_df[COL].shift(1))

cum_ret_df = pd.DataFrame({DATE_COL: m_df[DATE_COL]})
for COL in MARKET_COLS:
    cum_ret_df[COL] = np.exp(rets_df[COL].cumsum()) - 1.0

#Trailing rolling volt. (backward looking to avoid bias from look ahead).
vol_df = pd.DataFrame({DATE_COL: m_df[DATE_COL]})

for window, min_p in ((30,25), (60,50)):
    for COL in MARKET_COLS:
        vol_df[f"{COL}_vol_{window}d"] = rets_df[COL].rolling(window = window, min_periods = min_p).std()

print(
    "Last valid date in returns:", 
    rets_df
    .loc[ rets_df["gold"].notna(), DATE_COL ]
    .iloc[-1].date()
)

print(
    "Last valid date in 30d vol. :", 
    vol_df
    .loc[ vol_df["gold_vol_30d"].notna(), DATE_COL ]
    .iloc[-1].date()
)

for out_df, fname in [
    (rets_df, "market_returns.csv"),
    (cum_ret_df, "market_cumulative_returns.csv"),
    (vol_df, "market_volatility.csv"),
]:
    temp = out_df.copy()
    temp[DATE_COL] = temp[DATE_COL].dt.strftime("%Y-%m-%d")
    temp.to_csv(os.path.join(DATA_FOLDER, fname, index = False)

print("Saved returns, cumulative returns, and rolling volatility to", DATA_FOLDER)
                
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
