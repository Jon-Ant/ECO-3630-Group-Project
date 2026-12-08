import pandas as pd
import os


raw_files = [
    "GOLD_raw.csv",
    "WTI_raw.csv",
    "COPPER_raw.csv",
    "AUD_raw.csv",
    "CAD_raw.csv",
    "ZAR_raw.csv",
    "JPY_raw.csv",
    "EUR_raw.csv",
    "DXY_raw.csv"]

raw_file_FSI = "FSI_raw.csv"

clean_names = {
    "GOLD_raw.csv": ("GOLD_clean.csv", "gold_price"),
    "WTI_raw.csv": ("WTI_clean.csv", "wti_price"),
    "COPPER_raw.csv": ("COPPER_clean.csv", "copper_price"),
    "AUD_raw.csv": ("AUD_clean.csv", "aud_usd"),
    "CAD_raw.csv": ("CAD_clean.csv", "cad_usd"),
    "ZAR_raw.csv": ("ZAR_clean.csv", "zar_usd"),
    "JPY_raw.csv": ("JPY_clean.csv", "jpy_usd"),
    "EUR_raw.csv": ("EUR_clean.csv", "eur_usd"),
    "DXY_raw.csv": ("DXY_clean.csv", "dxy_price")
    }

clean_names_FSI = {"FSI_raw.csv": ("FSI_clean.csv", "fsi_index")}

flip_currencies = {"CAD_raw.csv", "ZAR_raw.csv", "JPY_raw.csv"}

for file in raw_files:
    raw_path = os.path.join("data", "raw", file)
    clean_path = os.path.join("data", "clean", clean_names[file][0])
    date_col = "Date"
    value_col = clean_names[file][1]

    raw = pd.read_csv(raw_path)
    n_raw = len(raw)

    # looking at our date column and making sure its in dt format + normalized and sorted
    # Parse dates and print Nat failures using errors = "coerce"
    raw[date_col] = pd.to_datetime(raw[date_col], errors='coerce').dt.normalize()
    n_nat = raw[date_col].isna().sum()
    raw = raw.dropna(subset=[date_col]).drop_duplicates(subset=[date_col]).sort_values(date_col)

    value = pd.to_numeric(raw["Close"], errors="coerce")
    value = value.where(value > 0) # closing prices cant be negative or zero, so we replace those wit

    '''
    Yahoo Fin. quotes the AUD and EUR as USD per 1 foreign unit,
    however CAD, ZAR, and JPY are quoted as foreign units per 1 USD
    Inverting CAD, ZAR, and JPY would standarize all five currencies
    into the USD per 1 foreign unit format.

    This means a positive return signals that the foreign currency has strengthened/
    '''

    if file in flip_currencies:
        raw[value_col] = 1.0 / value
    else:
        raw[value_col] = value

    # keeping only the date and value columns
    clean_data = raw[[date_col, value_col]]
    os.makedirs(os.path.dirname(clean_path), exist_ok=True)
    clean_data.to_csv(clean_path, index=False)
print(f"Cleaned data saved to {clean_path}")
print(f" {file}: raw = {n_raw} -> clean = {len(clean_data)} (Nat dropped = {n_nat})")

# Cleaning the FSI raw data

FSI_path = "data/raw/FSI_raw.csv"
FSI_clean_path = "data/clean/FSI_clean.csv"
date_col = "Date"

FSI = pd.read_csv(FSI_path)
FSI[date_col] = pd.to_datetime(FSI[date_col], errors="coerce").dt.normalize()
FSI = FSI.dropna(subset=[date_col]).drop_duplicates(subset=[date_col]).sort_values(date_col)
FSI = FSI[(FSI[date_col] >= "2007-01-01") & (FSI[date_col] < "2026-01-01")].reset_index(drop=True)
for col in FSI.columns:
    if col != date_col:
        FSI[col] = pd.to_numeric(FSI[col], errors="coerce")

FSI[date_col] = FSI[date_col].dt.strftime("%Y-%m-%d")

os.makedirs(os.path.dirname(FSI_clean_path), exist_ok=True)
FSI.to_csv(FSI_clean_path, index=False)
print(f"FSI cleaned data saved to {FSI_clean_path}")
