import os
import pandas as pd
import yfinance as yf
import numpy as np

Tickers = {
    "WTI": "CL=F", #  Energy Commoditites : crude oil is a energy commodity that benchmarks oil which is a input in prodicing energy and fuel. This means that it reflects the industrial activity and fuel demands of global markets
    "COPPER": "HG=F", # copper is a indicator on the health of the growth and expansion in indusrtrial and construction activity. It allows us to withiness global activity and is sensitive to currency conditions and interest rates.
    "GOLD": "GC=F", # gold is coined as a safe haven for investors and is  used as a monetary asset and a hedge for flutuations in forgin exchange value of the US dollar
    "DXY": "DX-Y.NYB", # dollar index allow us to measure the strength of the Us dollar against foreign currencies and it also relates to the cost of commodities that are measured within the USD. The DXY increasing also meand that the dollar is strengthing while when it decreases it means that the dollar is weakening.
    "AUD": "AUDUSD=X", # australian dollar.  -> Austrailia is a big Commodity exporter and is a world leader in prodiucing and exporting commodities like iron ore, coal, gold, and natural gas. The Australian dollar is often considered a commodity currency because of the country's significant reliance on commodity exports.
    "EUR": "EURUSD=X", # usd per european euro -> The EURO is a gloabl currency that is shared with 20 EU Members and is used to look at the shift on the USD. It has a high forgin exchnage liquidity and can be compared as a benchmark to the others
    "CAD": "USDCAD=X",  # canadian dollar per usd -> We view it as a commodity currency due to its large relaince on Oil and natural resources and so its exchange rate should move with global commodity prices
    "ZAR": "USDZAR=X", #south african rand per usd the south african currency can also be considered a commodity currency and moves closely to global prices for commodities. As a net importer of oil and an exporter of gold we can see how the demand  heavily reliant on t
    "JPY": "USDJPY=X",}  # japanese yen per usd

START, END = "2007-01-01", "2026-01-01"
os.makedirs("data/raw", exist_ok = True)

fails = []

for name, symbol in Tickers.items():
    try:
        df = yf.download(symbol, start=START, end=END, auto_adjust=True, progress=False)

        # remove the double index headers if yfinance adds them
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df.to_csv(f"data/raw/{name}_raw.csv", index = True, index_label = "Date")

        print(f"\n-{name.upper()} ({symbol})")
        print("Rows:", len(df), "|Columns:", list(df.columns))
        print("Dates:", df.index.min().date(), "to", df.index.max().date())
        print("Missing values:\n", df.isna().sum())
        print(df.head(5))

    except Exception as e:
        print(f"Error downloading {name} ({symbol}): {e}")
        fails.append((name, symbol))

print(f"\nFailed to download data for {len(fails)} tickers:")
for name, symbol in fails:
    print(f"  - {name} ({symbol})")

ofr_file = "data/raw/FSI_raw.csv"
if os.path.exists(ofr_file):
    ofr = pd.read_csv(ofr_file)
    print("\n OFR FINANCIAL STRESS INDEX ")
    print("Rows:", len(ofr), "| Columns:", list(ofr.columns))
    print("Dates:", ofr.iloc[:, 0].min(), "to", ofr.iloc[:, 0].max())
    print("Missing values:\n", ofr.isna().sum())
    print(ofr.head(5))
else:
    fails.append("FSI.csv not found in data/raw/ (download from financialresearch.gov)")

# 5. Report any errors
print("\nERRORS")
print(fails if fails else "All files loaded")
