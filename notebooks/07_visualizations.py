import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style = "whitegrid")

CLEAN_FOLDER = "data/clean"
RESULTS_FOLDER = "data/results"
FIG_FOLDER = "figures"

os.makedirs(CLEAN_FOLDER, exist_ok = True)
os.makedirs(RESULTS_FOLDER, exist_ok = True)

COM_COLS = ["gols", "wti", "copper"]
CURY_COLS = ["aud", "cad", "zar", "jpy", "eur"]
ALL_ASSETS = COM_COLS + CURY_COLS

returns = pd.read_csv(os.path.join(CLEAN_FOLDER, "market_returns.csv"), parse_dates = ["Date"])
fsi = pd.read_csv(os.path.join(RESULTS_FOLDER, "stress_days.csv"), parse_dates = ["Date"])

corr_compare = pd.read_csv(os.path.join(CLEAN_FOLDER, "correlation_compare.csv"))
rolling_corr = pd.read_csv(os.path.join(RESULTS_FOLDER, "rolling_correlation.csv"))
rolling_corr_compare = pd.read_csv(os.path.join(RESULTS_FOLDER, "rolling_correlations_60d.csv"), parse_dates = ["Date"])

df = pd.merge(returns, fsi[["Date", "extreme_stress"]], on = ["Date"], how = "inner", validate = "one_to_one")
df["Regime"] = (
    df["extreme_stress"]
    .map({
        0: "Normal Days (<=95th pct.)",
        1: "Extreme Stress (>95th pct.)"
    })
    )

# ------------ Summary Statistics, Annualized Metrics & Tail Diagnostics ------------
print("--- Data Types & Non-Null Count ---")
print(df.info())
print("\n--- Summary Statistics ---")

summary_stats = df[ALL_ASSETS + ["dxy", "fsi"]].describe(percentiles = [0.05, 0.25, 0.5, 0.75, 0.95])
summary_stats["skew"] = df[ALL_ASSETS + ["dxy", "fsi"]].skew()
summary_stats["excess_kurtosis"] = df[ALL_ASSETS + ["dxy", "fsi"]].kurt()
summary_stats["ann_mean_pct"] = df[ALL_ASSETS + ["dxy"]].mean() * 252 * 100
summary_stats["ann_vol_pct"] = df[ALL_ASSETS + ["dxy"]].std() * np.sqrt(252) * 100
summary_stats.to_csv(os.path.join(RESULTS_FOLDER, "summary_statistics.csv"))

tail_rows = []

for asset in ALL_ASSETS:
    r = df[asset].dropna()
    mu, sigma = stats.norm.fit(r)
    z = (r - mu) / sigma

    tail_rows.append({
        "asset": asset.upper(),
        "skew": r.skew(),
        "excess_kurtosis": r.kurt(),
        "obs_gt_3sd": int((z.abs() > 3).sum()),
        "norm_pred_3sd": round(2 * len(r) * stats.norm.sf(3), 1),
        "obs_gt_4sd": int((z.abs() > 4).sum()),
        "norm_pred_4sd": round(2 * len(r) * stats.norm.sf(4), 2)
    })

tail_df = pd.DataFrame(tail_rows)
print("\nTail Excedance V. Normal Benchmark")
print(tail_df)

tail_df.to_csv(os.path.join(RESULTS_FOLDER, "tail_normality_diagnostics.csv"), index = False)

# ------------ Univariable Visualizations ------------

'''
Figure 1: Normalized Density Hist. by Regime
Normal (other) days are 95% of the sample while Extreme (stress) days are 5%
stat = "density" | common_norm = False
Normalizes each group separately for comparable visuals 
'''

fig, axes = plt.subplots(2, 4, figsize = (16, 7), sharey = True)
axes = axes.flatten()

for i, asset in enumerate(ALL_ASSETS):
    sns.histplot(
        data = df,
        x = asset,
        hue = "Regime",
        bins = 45,
        stat = "density",
        common_norm = False,
        alpha = 0.45,
        legend = (i == 0),
        ax = axes[i]
    )
    axes[i].axvline(0, color = "black", linestyle = "--", linewidth = 1)
    axes[i].set_title(f"{asset.upper()} Log Return Density")
    axes[i].set_xlabel("Daily Log Return")

axes[-1].axis("off")
fig.suptitle("Return Distributions by Stress Regime [Normalized Density, 2007-2025]", fontsize = 14)

plt.tight_layout()
plt.savefig(os.path.join(FIG_FOLDER, "01_univariable_regime_densities.png"), dpi = 200, bbox_inches = "tight")
plt.close()

# ------------ Fig. 2: Boxplots reshaped Wide -> Long [pd.melt()] ------------
melted = pd.melt(df, id_vars = ["Date", "Regime"], value_vars = ALL_ASSETS, var_name = "Asset", value_name = "Log_Return")
melted["Asset"] = melted["Asset"].str.upper()

fig, ax = plt.subplots(figsize = (11, 5))

sns.boxplot(
    data = melted,
    x = "Asset",
    y = "Log_Return",
    hue = "Regime",
    palette = ["#1f77b4", "#ff7f0e"],
    ax = ax,
    fliersize = 2
)
ax.axhline(0, color = "black", linestyle = "--", linewidth = 0.8)
ax.set_title("Daily Return Dispersion and Tail Outliers: Normal V. Extreme Stress Days")
ax.set_ylabel("Daily Log Return")

plt.tight_layout()
plt.savefig(os.path.join(FIG_FOLDER, "02_univariable_return_boxplots.png"), dpi = 200, bbox_inches = "tight")
plt.close()

# ------------ Bivariable & Multivariable Visuals ------------

# ------------ Fig. 3: Annotated OFR FSI Time series w/ 95th pct. threshold ------------

cutoff = fsi["fsi"].quantile(0.95)
fig, ax = plt.subplots(figsize = (12, 4.5))

ax.plot(fsi["Date"], fsi["fsi"], color = "navy", linesidth = 1, label = "OFR FSI")
ax.axhline(cutoff, color = "crimson", linestyle = "--", linewidth = 1.2, label = f"95th Percentile: {cutoff:.2f}")
ax.fill_between(fsi["Date"], cutoff, fsi["fsi"], where = (fsi["fsi"] > cutoff), color = "crimson", alpha = 0.3, label = "Extreme Stress (>95th pct.)")

gfc_date = pd.Timestamp("2008-10-10")
covid_date = pd.Timestamp("2020-03-18")
gfc_val = fsi.loc[fsi["Date"] >= gfc_date, "fsi"].iloc[0]
covid_val = fsi.loc[fsi["Date"] >= covid_date, "fsi"].iloc[0]

ax.annotate("2008 Global Fin. Crisis", xy = (gfc_date, gfc_val),
            xytext = (pd.Timestamp("2010-01-01"), gfc_val * 0.85),
            arrowprops = dict(arrowstyle = "->", color = "black")
)
ax.annotate("2020 COVID-19 Fin. Crisis", xy = (covid_date, covid_val),
            xytext = (pd.Timestamp("2015-01-01"), covid_val + 2.5),
            arrowprops = dict(arrowstyle = "->", color = "black")
)

ax.set_title("OFR Fin. Stress Index (2007-2025) and Extreme Stress Threshold")
ax.set_ylabel("OFR FSI Lvl.")
ax.legend(loc = "upper right")

plt.tight_layout()
plt.savefig(os.path.join(FIG_FOLDER, "03_fsi_threshold.png"), dpi = 200, bbox_inches = "tight")
plt.close()

# ------------ Fig. 4: side by side Corr. Heatmap [-1, 1] ------------
piv_other = corr_compare.pivot(index = "commodity", colums = "currency", values = "corr_other")
piv_stress = corr_compare.pivot(index = "commodity", columns = "currency", values = "corr_stress")

for p in (piv_other, piv_stress):
    p.index = p.index.str.upper()
    p.colums = p.columns.str.upper()

fig, axes = plt.subplots(1, 2, figsize = (13, 5))
sns.heatmap(piv_other, annot = True, fmt = ".2f", cmap = "RdBu_r", vmin = -1, vmax = 1, ax = axes[0])
axes[0].set_title("Commodity-Currency Correlations: Normal Days")

sns.heatmap(piv_stress, annot = True, fmt = ".2f", cmap = "RdBu_r", vmin = -1, vmax = 1, ax = axes[1])
axes[1].set_title("Commodity-Currency Correlations: Extreme Stress Days")

plt.tight_layout()
plt.savefig(os.path.join(FIG_FOLDER, "04_correlation_heatmaps.png"), dpi = 200, bbox_inches = "tight")
plt.close()


# ------------ Fig. 5: Bivariate Scatter & Regression Slopes (Pearson & Spearman) ------------

key_pairs = [
    ("wti", "cad", "WTI Crude Oil", "CAD/USD"),
    ("gold", "aud", "Gold", "AUD/USD"),
    ("copper", "zar", "Copper", "ZAR/USD"),
    ("copper", "jpy", "Copper", "JPY/USD"),
    ("copper", "eur", "Copper", "EUR")
]

fig, axes = plt.subplots(1, 3, figsize = (16, 5), sharey = True)

for i, (com, cur, com_label, cur_label) in enumerate(key_pairs):
  for regime_val, color, label in [(0, "steelblue", "Normal Days"), (1, "crimson", "Extreme Stress")]:
    sub = df[df["extreme_stress"] == regime_val]
    sns.regplot(
        data = sub,
        x = com,
        y = cur,
        ax = axes[i],
        scatter_kws = {"alpha": 0.25, "s": 12},
        line_kws = {"linewidth": 2}, 
        color = color,
        label= label
    )
    r_p = df[com].corr(df[cur], method = "pearson")
    r_s = df[com].corr(df[cur], method = "spearman")

    axes[i].set_title(f"{com_label} V. {cur_label}\n(Pearson r = {r_p: .2f}, Spearman p = {r_s: .2f})")
    axes[i].set_xlabel(f"{com_label} Log Return")
    axes[i].set_ylabel(f"{cur_label} Log Return" if i == 0 else "")
    axes[i].set_legend

plt.tight_layout()
plt.savefig(os.path.join(FIG_FOLDER, "05_bivariable_scatter_regimes.png"), dpi = 200, bbox_inches = "tight")
plt.close()


# ------------ Fig. 6: Bivariate Scatter & Regression Slopes (Pearson & Spearman) ------------

fig, axes = plt.subplots(3, 1, figsize = (12, 9), sharex = True)

roll_specs = [
    ("wti", "cad", "wti_cad_corr_60d", "WTI Crude Oil - CAD/USD"),
    ("gold", "aud", "gold_aud_corr_60d", "Gold - AUD/USD"),
    ("copper", "zar", "Copper", "ZAR/USD"),
    ("copper", "jpy", "Copper", "JPY/USD"),
    ("copper", "eur", "Copper", "EUR"),
    ("gold", "jpy", "gold_jpy_corr_60d", "Gold - JPY/USD"),
]

for ax, (com, cur, col_name, title) in zip(axes, roll_specs):
  full_corr_val = df[com].corr(df[cur])

  ax.plot(rolling_corr["Date"], rolling_corr["col_name"], color = "navy", linewidth = 1, label = "60d Rolling Correlation")
  ax.axhline(full_corr_val, color = "crimson", linestyle = "--", linewidth = 1.2, label = f"Full sample Corr. = {full_corr_val: .2f}")
  ax.axhline(0, color = "grey", linewidth = 0.8)
  ax.set_ylim(-1, 1)
  ax.set_title(title)
  ax.set_ylabel("60d Rolling Correlation")
  ax.legend()

axes[-1].set_xlabel("Date")

plt.tight_layout()
plt.savefig(os.path.join(FIG_FOLDER, "06_rolling_correlations_vs_fullsample.png"), dpi = 200, bbox_inches = "tight")
plt.close()


fig, axes = plt.subplots(2, 4, figsize = (16, 7))
axes = axes.flatten()

for i, asset in enumerate(ALL_ASSETS):
  stats.probplot(df[asset].dropna(), dist = "norm", plot = axes[i])
  axes[i].set_title(f"{asset.upper()} QQ Plot")

axes[-1].axis("off")
fig.suptitle("Normal QQ Plots of Commodity and Currency Daily Log Returns", fontsize = 14)

plt.tight_layout()
plt.savefig(os.path.join(FIG_FOLDER, "07_normal_qq_plots.png"), dpi = 200, bbox_inches = "tight")
plt.close()

print(f"Saved summary statistics CSVs to {RESULTS_FOLDER}")
print(f"Saved a figures to {FIG_FOLDER}")
