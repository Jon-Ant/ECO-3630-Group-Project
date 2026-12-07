import os
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_FOLDER = "data/clean"
RESULTS_FOLDER = "data/results"
os.makedirs(RESULTS_FOLDER, exist_ok = True)

COM_COLS = ["gold", "wti", "copper"]
CURY_COLS = ["aud", "cad", "zar", "jpy", "eur"]
MARKET_COLS = COM_COLS + CURY_COLS
DATE_COL = "Date"

#  daily log returns sorted by date
returns_df = pd.read_csv(os.path.join(DATA_FOLDER, "market_returns.csv"))
returns_df[DATE_COL] = pd.to_datetime(returns_df[DATE_COL], format="%Y-%m-%d")
returns_df = returns_df.sort_values(DATE_COL).reset_index(drop=True)

# Pairwise non-missing obs. count next to corr.
ok = returns_df[MARKET_COLS].notna().astype(int)
pairwise_n = (ok.T @ ok).loc[COM_COLS, CURY_COLS]

print("Pairwise Non-missing Obs. Counts:")
print(pairwise_n)

'''
We compare the value and the rank of the correlations
to find whether extreme crisis can drive linear co-movement.
'''
# Linear Corr.
pearson_corr = (
    returns_df[MARKET_COLS]
    .corr(method = "pearson")
    .loc[COM_COLS, CURY_COLS]
)

#Ranked Corr.
spearman_corr = (
    returns_df[MARKET_COLS]
    .corr(method = "spearman")
    .loc[COM_COLS, CURY_COLS]
)

print("\n15 Commodity-Currency Pearson Corr.:")
print(pearson_corr.round(3))

print("\n15 Commodity-Currency Spearman Corr.")
print(spearman_corr.round(3))

# 60-day rolling correlations (avoid look ahead bias)
rolling_corr_df = pd.DataFrame({DATE_COL: returns_df[DATE_COL]})

for com in COM_COLS:
    for cury in CURY_COLS:
        rolling_corr_df[f"{com}_{cury}_corr_60d"] = (
            returns_df[com]
            .rolling(60, min_periods = 30)
            .corr(returns_df[cury])
        )

'''
valid_roll_corr_df = rolling_corr_df.dropna(how="all")
print("\nLatest 60-day rolling correlations:")
print(valid_roll_corr_df.iloc[-1].drop(DATE_COL))
''' #thinking about deleting this part, not necessary

# 4.  OLS regression for the commodity-currency pairings 
# [cury ~ com] against [cury ~ com + dxy] with HC# Robust SEs

reg_results = []
for com in COM_COLS:
    for cury in CURY_COLS:
        # Drop missing values 
        # switched sm for smf for ols
        #Use identical sample for both models so F-test and R^2 are comparable
        sub = returns_df[[cury, com, "dxy"]].dropna()

        m_simple = (
            smf
            .ols(f"{cury} ~ {cor} + dxy", data = sub)
            .fit(cov_type = "HC3")
        )
        
        m_full = (
            smf
            .ols(f"{cury} ~ {cor} + dxy", data = sub)
            .fit(cov_type = "HC3")
        )
#robust F-test for H0: beta_dxy = 0 (explanatory power for DXY?)
        f_test = m_full.f_test("dxy = 0")
        ci = m_full.conf_int().loc[com]

        reg_results.append({
            "commodity": com,
            "currency": cury,
            "n_obs": int(m_full.nobs),
            
            "beta_simple": m_simple.params[com],
            "r2_simple": m_simple.rsquared,
            
            "beta_commodity_ctrl": m_full.params[com],
            "beta_dxy": m_full.params["dxy"],
            "robust_se_com": m_full.bse[com], 
            
            "t_stat_com": m_full.tvalues[com],
            "p_value_com": m_full.pvalues[com],

            "ci_95_low": ci.iloc[0],
            "ci_95_high": ci.iloc[1],
            
            "r2_full": m_full.rsquared,
            "adj_r2_full": m_full.rsquared_adj,
            
            "dxy_f_stat": float(np.squeeze(f_test.fvalue)),
            "dxy_d_pval": float(np.squeeze(f_test.pvalue)),
        })

reg_results_df = pd.DataFrame(reg_results)
print("\nRegression Summary [Baseline V. DXY controlled, HC3 robust SEs]:")
print(reg_results_df.round(4))

# outputs to data/results/
(
    pearson_corr
    .reset_index()
    .rename(columns = {"index": "commodity"})
    .tocsv(os.path.join(RESULTS_FOLDER, "commodity_currency_correlations.csv"), index = False)
)

(
    spearman_corr
    .reset_index()
    .rename(columns = {"index": "commodity"})
    .to_csv(os.path.join(RESULTS_FOLDER, "commodity_currency_spearman.csv"), index = False)
)

rolling_out = rolling_corr_df.copy()
rolling_out[DATE_COL] = rolling_out[DATE_COL].dt.strftime("%Y-%m-%d")
rolling_out.to_csv(os.path.join(RESULTS_FOLDER, "rolling_correlations_60d.csv"), index=False)

reg_results_df.to_csv(os.path.join(RESULTS_FOLDER, "commodity_currency_regressions.csv"), index=False)
print("\nSaved mkt. analysis outputs to", RESULTS_FOLDER")
