import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

in_folder = "data/clean"        # where the input csv files are
out_folder = "data/results"     # where the results get saved
os.makedirs(out_folder, exist_ok = True)

commodities = ["gold", "wti", "copper"]
currencies = ["aud", "cad", "zar", "jpy", "eur"]
assets = commodities + currencies #acc. formula

returns_data = (
    pd.read_csv(f"{in_folder}/market_returns.csv", parse_dates = ["Date"])
    .sort_values("Date")
)

vol_data = (
    pd.read_csv(f"{in_folder}/market_volatility.csv", parse_dates = ["Date"])
    .sort_values("Date")
)

fsi_raw_data = pd.read_csv(f"{in_folder}/FSI_clean.csv", parse_dates = ["Date"])

#We shortern 'OFS' FSI into 'fsi' so formulas can parse without spaces 
fsi = (
    fsi_raw_data[ ["Date", "OFR FSI"] ]
    .rename(columns = {"OFR FSI": "fsi"} )
    .dropna()
    .drop_duplicates(subset = "Date", keep = "last")
    .sort_values("Date")
)

# Defining extreme stress days as those where the FSI is above the 95th percentile. We create a new column called "extreme_stress" that is 1 if the FSI is above the cutoff, and 0 otherwise.
cutoff = fsi["fsi"].quantile(0.95)
fsi["extreme_stress"] = (fsi["fsi"] > cutoff).astype(int)   # 1 = extreme, 0 = other

print("95th percentile OFR FSI cutoff:", round(cutoff, 4))
print(fsi["extreme_stress"].value_counts())

data = pd.merge(returns, fsi, on="Date", how="inner", validate = "one_to_one") #replaced left conct. for inner conct. & added validation
print(f"After merging returns + FSI: {len(data)} rows")

data = data.merge(data, vol, on="Date", how="left", validate = "one_to_one") #added one2one validation.

other_days = data[data["extreme_stress"] == 0]
stress_days = data[data["extreme_stress"] == 1]

# ---------- Part C1: do returns look different in stress?  ----------
# T-test, 95% CI, Cohen d.
rows = []
for asset in assets:
    s_vals = stress_days[asset].dropna()
    o_vals = other_days[asset].dropna()
    res = stats.ttest_ind(s_vals, o_vals, equal_var = False)
    ci = res.confidence_interval()

    pooled_sd = np.sqrt(
        ( (len(s_vals) - 1) * s_vals.var(ddof = 1) + (len(o_vals) - 1) * o_vals.var(ddof = 1) )
        / (len(s_vals) + len(o_vals) - 2)
    )
    
    mean_diff = s_vals.mean() - o_vals.mean()
    
    rows.append({
        "asset": asset,
        
        "other_mean": o_vals.mean(),
        "stress_mean": s_vals.mean(),
        
        "mean_diff": mean_diff,
        
        "ci_95_low": ci.low,
        "ci_95_high": ci.high,

        "cohen_d": mean_diff / pooled_sd

        "other_std": o_vals.std(),
        "stress_std": s_vals.std(),

        "t_stat": res.statistic,
        "p_value": res.pvalue,
    })
    
returns_compare = pd.DataFrame(rows)

print("\nReturns: Normal (other) vs Extreme (stress) Days:")
print(returns_compare.round(5))

# ---------- Part C2 looks if currency volatility is higher under stress ----------
# 30d Volt. Comparison (T-test + Cohen d.)
vol_rows = []
for cur in currencies:
    col = f"{cur}_vol_30d"
    if col in data.columns:            # only if the column exists
        s_vals = stress_days[col].dropna()
        o_vals = other_days[col].dropna()
        res = stats.ttest_ind(s_vals, o_vals, equal_var = False)
        ci = res.confidence_interval()

        pooled_sd = np.sqrt(
            ( (len(s_vals) - 1) * s_vals.var(ddof = 1) + (len(o_vals) - 1) * o_vals.var(ddof = 1) )
             / ( len(s_vals) + len(o_vals) - 2 )
        )

        mean_diff = s_vals.mean() - o_vals.mean()
        
        rows.append({
            "column": col,
            
            "other_mean": o_vals.mean(),
            "stress_mean": s_vals.mean(),

            "mean_diff": mean_diff,
            
            "ci_95_low": ci.low,
            "ci_95_high": ci.high,
            
            "cohen_d": mean_diff / pooled_sd,
            "t_stat": res.statistic,
            "p_value": res.pvalue,
        })
        
vol_compare = pd.DataFrame(vol_rows)

print("\n30d Currency volatility: Normal (other) days vs Extreme (stress) days:")
print(vol_compare.round(5))

# ---------- Part C3: Correlations on other days vs stress days ----------
# Pearson V. Spearman Corr.
corr_rows = []

for com in commodities:
    for cur in currencies:
        a = other_days[[com, cur]].dropna()
        b = stress_days[[com, cur]].dropna()
        
        corr_rows.append({
            "commodity": com,
            "currency": cur,
            
            "days_other": len(a),
            "days_stress": len(b),
            
            "corr_other": a[com].corr(a[cur]),
            "corr_stress": b[com].corr(b[cur]),
            "corr_change": b[com].corr(b[cur]) - a[com].corr(a[cur]),
            
            "spearman_other": a[com].corr(a[cur], method = "spearman"),
            "spearman_stress":b[com].corr(b[cur], method = "spearman"),
        })
        
corr_compare = pd.DataFrame(corr_rows)
print("\nCorrelations Pearson V. Spearman:")
print(corr_compare.round(3))

# ---------- Part D: regression with an interaction term ----------
# HC3 Ses & Conditional Slopes
# cur ~ com * fsi + dxy
reg_rows = []

for com in commodities:
    for cur in currencies:
        model = (
            smf.ols(f"{cur} ~ {com} * fsi + dxy", data = data).fit(cov_type = "HC3")
        )
        inter_term = f"{com}: fsi"
        low, high = model.conf_int().loc["inter_term"]

        beta_com = model.params[com]
        delta_inter = model.params[inter_term]

        # We evaluate actual conditional slopes at the normal mean FSI V. stress mean FSI
        slope_normal = beta_com + delta_inter * fsi_normal_mean
        slope_stress = beta_com + delta_inter * fsi_stress_mean
        
        reg_rows.append({
            "commodity": com,
            "currency": cur,
            
            "n_obs": int(model.nobs),
            "beta_commodity": beta_com,
            "gamma_fsi": model.params["fsi"],
            "delta_interaction": delta_inter,
            
            "robust_se_delta": model.bse[inter_term],
            "p_value_delta": model.pvalues[inter_term],
            
            "ci_low": low,
            "ci_high": high,
            
            "slope_at_normal_fsi": slope_normal,
            "slope_at_stress_fsi": slope_stress,
            
            "r_squared": model.rsquared,
        })
        
regression = pd.DataFrame(reg_rows)
print("\nInteraction regressions (Full sample, HC3 robust SEs):")
print(regression.round(4))

# ---------- PART E: Robustness Exclude March-April 2020 COVID Schock ----------
covid_mask = (data["Date"] >= "2020-03-01") & (data["Date"] <= "2020-04-30")
no_covid = data[~covid_mask]

print(
    f"\nCOVID Sensitivity check: dropped {covid_mask.sum()} rows (from Mar-Apr 2020), remaining rows = {len(no_covid)}"
)

sens_rows = []

for com in commodities:
    for cur in currencies:
        m_all = (
            smf.ols(f"{cur} ~ {com} * fsi + dxy", data = data).fit(cov_type = "HC3")
        )
        m_nocov = (
            smf.ols(f"{cur} ~ {com} * fsi + dxy", data = no_covid).fit(cov_type = "HC3")
        )
        inter_term = f"{com}: fsi"
        sens_rows.append({
            "commodity": com,
            "currency": cur,
            "corr_all": data[com].corr(data[cur]),
            "corr_no_covid": no_covid[com].corr(no_covid[cur]),
            "delta_all": m_all.params[inter_term],
            "pval_all": m_all.pvalues[inter_term],
            "delta_no_covid": m_nocov.params[inter_term],
            "pval_no_covid": m_nocov.pvalues[inter_term],
            "r2_all": m_all.rsquared,
            "r2_no_covid": m_nocov.rsquared,
        })

covid_sens = pd.DataFrame(sens_rows)

print("n/COVID Sensitivity Check (All days V. Excluding Mar-Apr 2020):")
print(covid_sens.round(4))

# ---------- save everything ----------
fsi.to_csv(f"{out_folder}/stress_days.csv", index=False)
returns_compare.to_csv(f"{out_folder}/returns_compare.csv", index=False)
vol_compare.to_csv(f"{out_folder}/volatility_compare.csv", index=False)
corr_compare.to_csv(f"{out_folder}/correlation_compare.csv", index=False)
regression.to_csv(f"{out_folder}/interaction_regressions.csv", index=False)
covid_sens.to_cxv(f"{out_folder}/covid_sensitivity_check.csv", index = False)
print("\nSaved Stress analysis results to", out_folder)
