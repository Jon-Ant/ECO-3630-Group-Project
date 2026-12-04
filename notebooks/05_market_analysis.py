import os
import pandas as pd
import statsmodels.api as sm

DATA_FOLDER = "data/clean"
COM_COLS = ["gold", "wti", "copper"]
CURY_COLS = ["aud", "cad", "zar", "jpy", "eur"]
MARKET_COLS = COM_COLS + CURY_COLS
DATE_COL = "Date"

#  daily log returns sorted by date
returns_df = pd.read_csv(os.path.join(DATA_FOLDER, "market_returns.csv"))
returns_df[DATE_COL] = pd.to_datetime(returns_df[DATE_COL], format="%Y-%m-%d")
returns_df = returns_df.sort_values(DATE_COL).reset_index(drop=True)

# Corr matrix for the comm-curr pairs
full_corr = returns_df[MARKET_COLS].corr()
pairs_corr = full_corr.loc[COM_COLS, CURY_COLS]

print("15 Commodity-Currency Pair Correlations:")
print(pairs_corr.round(3))

# 60-day rolling correlations
rolling_corr_df = pd.DataFrame()
rolling_corr_df[DATE_COL] = returns_df[DATE_COL]

for com in COM_COLS:
    for cury in CURY_COLS:
        col_name = com + "_" + cury + "_corr_60d"
        rolling_corr_df[col_name] = returns_df[com].rolling(60, min_periods=30).corr(returns_df[cury])

valid_roll_corr_df = rolling_corr_df.dropna(how="all")
print("\nLatest 60-day rolling correlations:")
print(valid_roll_corr_df.iloc[-1].drop(DATE_COL))

# 4.  OLS regression for the commodity-currency pairings
reg_results = []
for com in COM_COLS:
    for cury in CURY_COLS:
        # Drop missing values only for this specific pair
        pair_df = returns_df[[cury, com]].dropna()

        y = pair_df[cury]
        X = sm.add_constant(pair_df[com])

        model = sm.OLS(y, X).fit()
        ci = model.conf_int().loc[com]

        reg_results.append({
            "commodity": com,
            "currency": cury,
            "n_obs": int(model.nobs),
            "alpha": model.params["const"],
            "beta": model.params[com],
            "std_err": model.bse[com],
            "t_stat": model.tvalues[com],
            "p_value": model.pvalues[com],
            "ci_95_low": ci.iloc[0],
            "ci_95_high": ci.iloc[1],
            "r_squared": model.rsquared,})

reg_results_df = pd.DataFrame(reg_results)
print("\nRegression Summary (15 Pairs):")
print(reg_results_df.round(3))

# outputs to data/clean/
pairs_corr_out = pairs_corr.reset_index()
pairs_corr_out.columns = ["commodity"] + CURY_COLS
pairs_corr_out.to_csv(os.path.join(DATA_FOLDER, "commodity_currency_correlations.csv"), index=False)

rolling_out = rolling_corr_df.copy()
rolling_out[DATE_COL] = rolling_out[DATE_COL].dt.strftime("%Y-%m-%d")
rolling_out.to_csv(os.path.join(DATA_FOLDER, "rolling_correlations_60d.csv"), index=False)

reg_results_df.to_csv(os.path.join(DATA_FOLDER, "commodity_currency_regressions.csv"), index=False)