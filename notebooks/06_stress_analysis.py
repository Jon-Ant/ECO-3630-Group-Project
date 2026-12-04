import pandas as pd
import statsmodels.api as sm

in_folder = "data/clean"        # where the input csv files are
out_folder = "data/results"     # where the results get saved

commodities = ["gold", "wti", "copper"]
currencies = ["aud", "cad", "zar", "jpy", "eur"]
fsi_name = "OFR FSI"

returns_data = pd.read_csv(f"{in_folder}/market_returns.csv")
vol_data = pd.read_csv(f"{in_folder}/market_volatility.csv")
fsi_data = pd.read_csv(f"{in_folder}/FSI_clean.csv")

# make sure the Date column is a real date, and sort oldest to newest
for data in (returns_data, vol_data, fsi_data):
    data["Date"] = pd.to_datetime(data["Date"])
returns = returns_data.sort_values("Date")
vol = vol_data.sort_values("Date")

# keep only the FSI columns we need, drop empty rows and duplicate dates
FSI = fsi_data[["Date", fsi_name]]
FSI = FSI.dropna()
fsi = FSI.drop_duplicates(subset="Date", keep="last").sort_values("Date")

# Defining extreme stress days as those where the FSI is above the 95th percentile. We create a new column called "extreme_stress" that is 1 if the FSI is above the cutoff, and 0 otherwise.
cutoff = fsi[fsi_name].quantile(0.95)
fsi["extreme_stress"] = (fsi[fsi_name] > cutoff).astype(int)   # 1 = extreme, 0 = other

print("95th percentile cutoff:", round(cutoff, 4))
print(fsi["extreme_stress"].value_counts())

data = returns.merge(fsi, on="Date", how="left")
data = data.merge(vol, on="Date", how="left")

other_days = data[data["extreme_stress"] == 0]
stress_days = data[data["extreme_stress"] == 1]

# ---------- Part C1: do returns look different in stress? ----------
rows = []
for asset in commodities + currencies:
    rows.append({
        "asset": asset,
        "other_mean": other_days[asset].mean(),
        "stress_mean": stress_days[asset].mean(),
        "other_std": other_days[asset].std(),
        "stress_std": stress_days[asset].std(),
    })
returns_compare = pd.DataFrame(rows)
returns_compare["mean_diff"] = returns_compare["stress_mean"] - returns_compare["other_mean"]
print("\nReturns: other days vs stress days")
print(returns_compare.round(5))

# looks at if currency volatility higher in stress? ----------
rows = []
for cur in currencies:
    col = cur + "_vol_30d"
    if col in data.columns:            # only if the column exists
        rows.append({
            "column": col,
            "other_mean": other_days[col].mean(),
            "stress_mean": stress_days[col].mean(),
        })
vol_compare = pd.DataFrame(rows)
print("\nCurrency volatility: other days vs stress days")
print(vol_compare.round(5))

# Correlations on other days vs stress days 
rows = []
for com in commodities:
    for cur in currencies:
        a = other_days[[com, cur]].dropna()
        b = stress_days[[com, cur]].dropna()
        rows.append({
            "commodity": com,
            "currency": cur,
            "days_other": len(a),
            "days_stress": len(b),
            "corr_other": a[com].corr(a[cur]),
            "corr_stress": b[com].corr(b[cur]),})
        
corr_compare = pd.DataFrame(rows)
corr_compare["corr_change"] = corr_compare["corr_stress"] - corr_compare["corr_other"]
print("\nCorrelations: other days vs stress days")
print(corr_compare.round(3))

# ---------- Part D: regression with an interaction term ----------
# currency = a + b*commodity + c*FSI + d*(commodity * FSI)
# d is the key number: it shows how the commodity-currency link changes as stress rises
rows = []
for com in commodities:
    for cur in currencies:
        sub = data[[cur, com, fsi_name]].dropna().copy()
        sub["interaction"] = sub[com] * sub[fsi_name]

        y = sub[cur]
        X = sm.add_constant(sub[[com, fsi_name, "interaction"]])
        model = sm.OLS(y, X).fit()

        low, high = model.conf_int().loc["interaction"]
        rows.append({
            "commodity": com,
            "currency": cur,
            "n_obs": int(model.nobs),
            "beta_commodity": model.params[com],
            "gamma_fsi": model.params[fsi_name],
            "delta_interaction": model.params["interaction"],
            "p_value_delta": model.pvalues["interaction"],
            "ci_low": low,
            "ci_high": high,
            "r_squared": model.rsquared,
        })
regression = pd.DataFrame(rows)
print("\nInteraction regressions")
print(regression.round(4))

# ---------- save everything ----------
import os
os.makedirs(out_folder, exist_ok=True)
fsi.to_csv(f"{out_folder}/stress_days.csv", index=False)
returns_compare.to_csv(f"{out_folder}/returns_compare.csv", index=False)
vol_compare.to_csv(f"{out_folder}/volatility_compare.csv", index=False)
corr_compare.to_csv(f"{out_folder}/correlation_compare.csv", index=False)
regression.to_csv(f"{out_folder}/interaction_regressions.csv", index=False)
print("\nSaved results to", out_folder)