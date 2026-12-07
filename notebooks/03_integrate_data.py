import os
import pandas as pd

os.makedirs(os.path.join("data", "clean"), exist_ok=True)
DATE_COL = "Date"



merge_data = [
    ("gold", "data/clean/GOLD_clean.csv", {"gold_price": "gold"}),
    ("wti", "data/clean/WTI_clean.csv", {"wti_price": "wti"}),
    ("copper", "data/clean/COPPER_clean.csv", {"copper_price": "copper"}),
    ("aud", "data/clean/AUD_clean.csv", {"aud_usd": "aud"}),
    ("cad", "data/clean/CAD_clean.csv", {"cad_usd": "cad"}),
    ("zar", "data/clean/ZAR_clean.csv", {"zar_usd": "zar"}),
    ("jpy", "data/clean/JPY_clean.csv", {"jpy_usd": "jpy"}),
    ("eur", "data/clean/EUR_clean.csv", {"eur_usd": "eur"}),
    ("dxy", "data/clean/DXY_clean.csv", {"dxy_price": "dxy"}),
    ("fsi", "data/clean/FSI_clean.csv", None),]

master_df = None

for name, path, rename_map in merge_data:
    df = pd.read_csv(path)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], format="%Y-%m-%d")

    if rename_map:
        df = df.rename(columns=rename_map)
        
    if name == "fsi":
        df = df.rename(
            columns={c: c.strip().lower().replace(" ", "_") for c in df.columns if c != DATE_COL}
        )
    
    if master_df is None:
        master_df = df
        print(f"Base ({name}): {len(master_df)} rows")

    # Validat Prevents Duplication, opting for outer merge keeps all trading dates
    else:
        master_df = pd.merge(
            master_df, df, on = DATE_COL, how = "outer", validate = "one_to_one"
        )
        print(f"After merging {name}: {len(master_df)} rows ({len( master_df.dropna() )} complete)"
        
master_df = master_df.sort_values(DATE_COL).reset_index(drop=True)

print("Shape:", master_df.shape)
print("Duplicate dates:", master_df[DATE_COL].duplicated().sum())
print("Date range:", master_df[DATE_COL].min().date(), "to", master_df[DATE_COL].max().date())
print("\nMissing values by column:\n", master_df.isna().sum())

# saving the  master dataset 
out_df = master_df.copy()
out_path = os.path.join("data", "clean", "master_market_data.csv")
out_df.to_csv(out_path, index=False)
print(f"\nSaved {out_path}")
