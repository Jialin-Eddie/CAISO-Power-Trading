"""
ts_modeling.py — CAISO SP15 Time Series Modeling
Benth-style spike separation + ARIMA + VAR + Naive benchmarks
"""
import warnings
warnings.filterwarnings("ignore")

import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf
from scipy.stats import poisson, expon
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ── paths ─────────────────────────────────────────────────────────────────────
ROOT = "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy"
FIG_DIR = os.path.join(ROOT, "output", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("1. LOADING DATA")
print("=" * 70)

def load_parquets(folder):
    files = sorted(glob.glob(os.path.join(ROOT, "data", "raw", folder, "*.parquet")))
    dfs = []
    for f in files:
        df = pd.read_parquet(f)
        df["Time"] = pd.to_datetime(df["Time"]).dt.tz_convert("UTC")
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

# DAM LMP — SP15 only, daily average
lmp_raw = load_parquets("dam_lmp")
sp15 = lmp_raw[lmp_raw["Location"] == "TH_SP15_GEN-APND"].copy()
sp15 = sp15.set_index("Time").sort_index()
daily_sp15 = sp15["LMP"].resample("D").mean()
daily_sp15.name = "LMP"

# Load — daily average
load_raw = load_parquets("load_actual")
load_raw = load_raw.set_index("Time").sort_index()
daily_load = load_raw["Load"].resample("D").mean()
daily_load.name = "Load"

# Fuel mix — Solar daily average
fuel_raw = load_parquets("fuel_mix")
fuel_raw = fuel_raw.set_index("Time").sort_index()
daily_solar = fuel_raw["Solar"].resample("D").mean()
daily_solar.name = "Solar"

# Align on common dates
common_idx = daily_sp15.index.intersection(daily_load.index).intersection(daily_solar.index)
daily_sp15 = daily_sp15.loc[common_idx]
daily_load  = daily_load.loc[common_idx]
daily_solar = daily_solar.loc[common_idx]

print(f"Date range: {common_idx[0].date()} → {common_idx[-1].date()}")
print(f"Total days: {len(common_idx)}")
print(f"SP15 LMP  — mean={daily_sp15.mean():.2f}, std={daily_sp15.std():.2f}, min={daily_sp15.min():.2f}, max={daily_sp15.max():.2f}")
print(f"Load      — mean={daily_load.mean():.2f}")
print(f"Solar     — mean={daily_solar.mean():.2f}")

# ══════════════════════════════════════════════════════════════════════════════
# 2. SPIKE SEPARATION (BENTH-STYLE)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("2. SPIKE SEPARATION (Benth-style)")
print("=" * 70)

mean_price = daily_sp15.mean()
std_price  = daily_sp15.std()
threshold  = mean_price + 3 * std_price

is_spike          = daily_sp15 > threshold
spike_component   = daily_sp15.where(is_spike, 0)
base_component    = daily_sp15.copy().astype(float)
base_component[is_spike] = np.nan
base_component    = base_component.interpolate(method="time")

n_spikes     = is_spike.sum()
spike_freq   = n_spikes / len(daily_sp15) * 100
spike_mags   = daily_sp15[is_spike] - threshold

print(f"Threshold (mean + 3σ): {threshold:.2f} $/MWh")
print(f"Spike days: {n_spikes} / {len(daily_sp15)} ({spike_freq:.1f}%)")
if len(spike_mags) > 0:
    print(f"Spike magnitude — mean={spike_mags.mean():.2f}, max={spike_mags.max():.2f}")

# ── Fig: spike separation visualisation ──
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(base_component.index, base_component.values, color="steelblue", lw=1.2, label="Base component")
spike_dates = daily_sp15.index[is_spike]
ax.scatter(spike_dates, daily_sp15[is_spike].values, color="red", zorder=5, s=50, label=f"Spike days (n={n_spikes})")
ax.axhline(threshold, color="orange", ls="--", lw=1, label=f"Threshold ({threshold:.1f})")
ax.set_title("SP15 Daily LMP — Benth Spike Separation")
ax.set_xlabel("Date")
ax.set_ylabel("LMP ($/MWh)")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "ts_05_spike_separation.png"), dpi=150)
plt.close()
print("Saved: ts_05_spike_separation.png")

# ── Poisson fit on spike counts ──
monthly_spike_counts = is_spike.resample("ME").sum()
lambda_hat = monthly_spike_counts.mean()
print(f"\nPoisson fit: λ = {lambda_hat:.3f} spikes/month")

max_k = max(int(monthly_spike_counts.max()) + 2, 5)
k_vals = np.arange(0, max_k + 1)
actual_counts  = np.array([(monthly_spike_counts == k).sum() for k in k_vals])
expected_counts = poisson.pmf(k_vals, lambda_hat) * len(monthly_spike_counts)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.bar(k_vals - 0.2, actual_counts,  width=0.35, label="Actual",   color="steelblue", alpha=0.8)
ax.bar(k_vals + 0.2, expected_counts, width=0.35, label="Poisson fit", color="tomato",    alpha=0.8)
ax.set_title(f"Monthly Spike Count Distribution (λ={lambda_hat:.2f})")
ax.set_xlabel("Spikes per month")
ax.set_ylabel("Count")
ax.legend()

ax = axes[1]
if len(spike_mags) >= 2:
    loc_exp, scale_exp = expon.fit(spike_mags, floc=0)
    print(f"Exponential fit on spike magnitudes: scale (mean excess) = {scale_exp:.2f}")
    x_range = np.linspace(0, spike_mags.max() * 1.1, 200)
    ax.hist(spike_mags.values, bins=max(5, n_spikes // 2), density=True,
            color="tomato", alpha=0.7, label="Spike magnitudes")
    ax.plot(x_range, expon.pdf(x_range, loc=0, scale=scale_exp),
            "k-", lw=2, label=f"Exp fit (scale={scale_exp:.1f})")
    ax.set_title("Spike Magnitude Distribution (excess above threshold)")
    ax.set_xlabel("Magnitude ($/MWh above threshold)")
    ax.set_ylabel("Density")
    ax.legend()
else:
    ax.text(0.5, 0.5, "Insufficient spike data for Exp fit",
            ha="center", va="center", transform=ax.transAxes)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "ts_05_spike_distribution.png"), dpi=150)
plt.close()
print("Saved: ts_05_spike_distribution.png")

# ══════════════════════════════════════════════════════════════════════════════
# 2b. ARIMA ON BASE COMPONENT
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("2b. ARIMA on Base Component (spike-separated)")
print("─" * 50)

n_total   = len(base_component)
n_train   = int(n_total * 0.8)
base_train = base_component.iloc[:n_train]
base_test  = base_component.iloc[n_train:]

best_aic_base = np.inf
best_order_base = (0, 1, 0)
for p in range(0, 5):
    for q in range(0, 5):
        try:
            res = ARIMA(base_train, order=(p, 1, q)).fit()
            if res.aic < best_aic_base:
                best_aic_base  = res.aic
                best_order_base = (p, 1, q)
        except Exception:
            continue

print(f"Best ARIMA order (base): {best_order_base}, AIC={best_aic_base:.2f}")

arima_base_model = ARIMA(base_train, order=best_order_base).fit()
base_fc = arima_base_model.forecast(steps=len(base_test))
base_fc.index = base_test.index

base_rmse = np.sqrt(mean_squared_error(base_test, base_fc))
base_mae  = mean_absolute_error(base_test, base_fc)
base_mape = np.mean(np.abs((base_test.values - base_fc.values) / base_test.values)) * 100
print(f"ARIMA(base) — RMSE={base_rmse:.3f}, MAE={base_mae:.3f}, MAPE={base_mape:.2f}%")

# ══════════════════════════════════════════════════════════════════════════════
# 3. ARIMA BASELINE (raw daily avg)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("3. ARIMA BASELINE (raw daily SP15 LMP)")
print("=" * 70)

raw_train = daily_sp15.iloc[:n_train]
raw_test  = daily_sp15.iloc[n_train:]

best_aic_raw = np.inf
best_order_raw = (0, 1, 0)
for p in range(0, 5):
    for q in range(0, 5):
        try:
            res = ARIMA(raw_train, order=(p, 1, q)).fit()
            if res.aic < best_aic_raw:
                best_aic_raw  = res.aic
                best_order_raw = (p, 1, q)
        except Exception:
            continue

print(f"Best ARIMA order (raw): {best_order_raw}, AIC={best_aic_raw:.2f}")

arima_raw_model = ARIMA(raw_train, order=best_order_raw).fit()

# In-sample fitted values
in_sample_pred = arima_raw_model.fittedvalues

# Out-of-sample forecast with confidence intervals
fc_res  = arima_raw_model.get_forecast(steps=len(raw_test))
raw_fc  = fc_res.predicted_mean
raw_fc.index = raw_test.index
raw_fc_ci   = fc_res.conf_int()
raw_fc_ci.index = raw_test.index

raw_rmse = np.sqrt(mean_squared_error(raw_test, raw_fc))
raw_mae  = mean_absolute_error(raw_test, raw_fc)
raw_mape = np.mean(np.abs((raw_test.values - raw_fc.values) / raw_test.values)) * 100
print(f"ARIMA(raw) OOS — RMSE={raw_rmse:.3f}, MAE={raw_mae:.3f}, MAPE={raw_mape:.2f}%")

# Residual diagnostics
resid = arima_raw_model.resid.dropna()
lb_result = acorr_ljungbox(resid, lags=[10], return_df=True)
lb_pval = lb_result["lb_pvalue"].iloc[0]
print(f"Ljung-Box test (lag=10): stat={lb_result['lb_stat'].iloc[0]:.3f}, p={lb_pval:.4f}")
if lb_pval > 0.05:
    print("  → Residuals appear white noise (p > 0.05)")
else:
    print("  → Residual autocorrelation remains (p ≤ 0.05)")

# ── Fig: in-sample fit + residual ACF ──
fig, axes = plt.subplots(2, 1, figsize=(14, 10))

ax = axes[0]
ax.plot(raw_train.index, raw_train.values, color="steelblue", lw=1, label="Actual (train)")
ax.plot(raw_train.index, in_sample_pred.loc[raw_train.index].values,
        color="darkorange", lw=1, ls="--", label="ARIMA fitted")
ax.set_title(f"ARIMA{best_order_raw} In-Sample Fit (raw LMP)")
ax.set_xlabel("Date")
ax.set_ylabel("LMP ($/MWh)")
ax.legend()

ax = axes[1]
plot_acf(resid, ax=ax, lags=30, title="ACF of ARIMA Residuals")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "ts_05_arima_diagnostics.png"), dpi=150)
plt.close()
print("Saved: ts_05_arima_diagnostics.png")

# ══════════════════════════════════════════════════════════════════════════════
# 4. NAIVE BENCHMARKS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("4. NAIVE BENCHMARKS")
print("=" * 70)

# Naive lag-1: use training last value as first step, then walk forward using actuals
naive1 = raw_test.shift(1)
naive1.iloc[0] = raw_train.iloc[-1]

naive7 = raw_test.shift(7)
for i in range(min(7, len(raw_test))):
    if i < 7:
        idx_in_train = n_train - 7 + i
        if idx_in_train >= 0:
            naive7.iloc[i] = daily_sp15.iloc[idx_in_train]

mask1 = naive1.notna()
mask7 = naive7.notna()

def mape(actual, pred):
    mask = actual != 0
    return np.mean(np.abs((actual[mask] - pred[mask]) / actual[mask])) * 100

n1_rmse = np.sqrt(mean_squared_error(raw_test[mask1], naive1[mask1]))
n1_mae  = mean_absolute_error(raw_test[mask1], naive1[mask1])
n1_mape = mape(raw_test[mask1], naive1[mask1])

n7_rmse = np.sqrt(mean_squared_error(raw_test[mask7], naive7[mask7]))
n7_mae  = mean_absolute_error(raw_test[mask7], naive7[mask7])
n7_mape = mape(raw_test[mask7], naive7[mask7])

print(f"Naive(lag-1) — RMSE={n1_rmse:.3f}, MAE={n1_mae:.3f}, MAPE={n1_mape:.2f}%")
print(f"Naive(lag-7) — RMSE={n7_rmse:.3f}, MAE={n7_mae:.3f}, MAPE={n7_mape:.2f}%")

# ══════════════════════════════════════════════════════════════════════════════
# 5. MODEL COMPARISON TABLE
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("5. MODEL COMPARISON TABLE")
print("=" * 70)

comparison = [
    ("Naive (lag-1)",            n1_rmse,   n1_mae,   n1_mape,   "Yesterday's price"),
    ("Naive (lag-7)",            n7_rmse,   n7_mae,   n7_mape,   "Same-weekday last week"),
    (f"ARIMA{best_order_raw} (raw)",  raw_rmse,  raw_mae,  raw_mape,  "Auto-selected by AIC"),
    (f"ARIMA{best_order_base} (base+spike)", base_rmse, base_mae, base_mape, "Spike-separated base"),
]

header = f"{'Model':<35} {'RMSE':>8} {'MAE':>8} {'MAPE%':>8}  Notes"
print(header)
print("-" * len(header))
for row in comparison:
    print(f"{row[0]:<35} {row[1]:>8.3f} {row[2]:>8.3f} {row[3]:>8.2f}  {row[4]}")

# ══════════════════════════════════════════════════════════════════════════════
# 6. HOLDOUT FORECAST VISUALISATION (last 30 days of test)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("6. HOLDOUT FORECAST VISUALISATION (last 30 days)")
print("=" * 70)

n_plot = min(30, len(raw_test))
plot_actual = raw_test.iloc[-n_plot:]
plot_arima  = raw_fc.iloc[-n_plot:]
plot_naive1 = naive1.iloc[-n_plot:]
plot_ci_lo  = raw_fc_ci.iloc[-n_plot:, 0]
plot_ci_hi  = raw_fc_ci.iloc[-n_plot:, 1]

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(plot_actual.index, plot_actual.values, "k-", lw=1.5, label="Actual")
ax.plot(plot_arima.index, plot_arima.values, "b--", lw=1.2, label=f"ARIMA{best_order_raw}")
ax.fill_between(plot_arima.index, plot_ci_lo, plot_ci_hi,
                alpha=0.2, color="blue", label="95% CI")
ax.plot(plot_naive1.index, plot_naive1.values, "g:", lw=1.2, label="Naive (lag-1)")
ax.set_title("Holdout Forecast — Last 30 Days of Test Set")
ax.set_xlabel("Date")
ax.set_ylabel("LMP ($/MWh)")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "ts_05_holdout_forecast.png"), dpi=150)
plt.close()
print("Saved: ts_05_holdout_forecast.png")

# ══════════════════════════════════════════════════════════════════════════════
# 7. VAR EXPLORATION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("7. VAR EXPLORATION")
print("=" * 70)

df_var = pd.DataFrame({"LMP": daily_sp15, "Load": daily_load, "Solar": daily_solar})
df_var = df_var.dropna()

def adf_test(series, name):
    result = adfuller(series.dropna(), autolag="AIC")
    stat, pval = result[0], result[1]
    stationary = pval < 0.05
    print(f"  ADF({name}): stat={stat:.3f}, p={pval:.4f} → {'STATIONARY' if stationary else 'NON-STATIONARY'}")
    return stationary

print("Stationarity tests (ADF):")
lmp_stat   = adf_test(df_var["LMP"],   "LMP")
load_stat  = adf_test(df_var["Load"],  "Load")
solar_stat = adf_test(df_var["Solar"], "Solar")

# Difference any non-stationary series
df_stationary = df_var.copy()
diff_note = []
if not lmp_stat:
    df_stationary["LMP"] = df_var["LMP"].diff()
    diff_note.append("LMP")
if not load_stat:
    df_stationary["Load"] = df_var["Load"].diff()
    diff_note.append("Load")
if not solar_stat:
    df_stationary["Solar"] = df_var["Solar"].diff()
    diff_note.append("Solar")

df_stationary = df_stationary.dropna()

if diff_note:
    print(f"  → First-differenced: {', '.join(diff_note)}")
    print("Stationarity after differencing:")
    adf_test(df_stationary["LMP"],   "ΔLMP")
    adf_test(df_stationary["Load"],  "ΔLoad")
    adf_test(df_stationary["Solar"], "ΔSolar")

# Fit VAR
var_model   = VAR(df_stationary[["LMP", "Load", "Solar"]])
var_results = var_model.fit(maxlags=7, ic="aic")
print(f"\nVAR selected lag order: {var_results.k_ar}")
print(var_results.summary())

# Granger causality
print("\nGranger Causality: Load → LMP")
gc_load = grangercausalitytests(df_stationary[["LMP", "Load"]], maxlag=7, verbose=False)
for lag, res in gc_load.items():
    f_pval = res[0]["ssr_ftest"][1]
    print(f"  lag={lag}: F-test p={f_pval:.4f} {'***' if f_pval < 0.01 else '**' if f_pval < 0.05 else '*' if f_pval < 0.1 else ''}")

print("\nGranger Causality: Solar → LMP")
gc_solar = grangercausalitytests(df_stationary[["LMP", "Solar"]], maxlag=7, verbose=False)
for lag, res in gc_solar.items():
    f_pval = res[0]["ssr_ftest"][1]
    print(f"  lag={lag}: F-test p={f_pval:.4f} {'***' if f_pval < 0.01 else '**' if f_pval < 0.05 else '*' if f_pval < 0.1 else ''}")

# Find significant lags
load_sig_lags  = [lag for lag, res in gc_load.items()  if res[0]["ssr_ftest"][1] < 0.05]
solar_sig_lags = [lag for lag, res in gc_solar.items() if res[0]["ssr_ftest"][1] < 0.05]
print(f"\nLoad→LMP significant lags (p<0.05):  {load_sig_lags}")
print(f"Solar→LMP significant lags (p<0.05): {solar_sig_lags}")

# ── Fig: VAR IRF ──
try:
    irf = var_results.irf(10)
    fig_irf = irf.plot(orth=False, figsize=(14, 8))
    fig_irf.suptitle("VAR Impulse Response Functions", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "ts_05_var_irf.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: ts_05_var_irf.png")
except Exception as e:
    print(f"IRF plot skipped: {e}")

# ── Fig: VAR variables time series ──
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
for ax, col, color, label in zip(axes,
                                  ["LMP", "Load", "Solar"],
                                  ["steelblue", "darkorange", "gold"],
                                  ["LMP ($/MWh)", "Load (MW)", "Solar (MW)"]):
    ax.plot(df_stationary.index, df_stationary[col].values, color=color, lw=0.8)
    ax.set_ylabel(label)
    ax.set_title(f"{'Δ' if col in diff_note else ''}{col} (Stationary)")
axes[-1].set_xlabel("Date")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "ts_05_var_series.png"), dpi=150)
plt.close()
print("Saved: ts_05_var_series.png")

# ══════════════════════════════════════════════════════════════════════════════
# 8. SUMMARY STATISTICS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("8. KEY SUMMARY")
print("=" * 70)
best_model = min(comparison, key=lambda x: x[1])
print(f"Best model by RMSE: {best_model[0]} (RMSE={best_model[1]:.3f})")
arima_vs_naive1 = (n1_rmse - raw_rmse) / n1_rmse * 100
print(f"ARIMA(raw) vs Naive(lag-1): {arima_vs_naive1:+.1f}% RMSE improvement")
print(f"Spike frequency: {spike_freq:.1f}% of days")
print(f"Poisson λ: {lambda_hat:.3f} spikes/month")
if len(spike_mags) >= 2:
    print(f"Exp fit scale (avg spike excess): {scale_exp:.2f} $/MWh")
print(f"Load→LMP significant at lags: {load_sig_lags}")
print(f"Solar→LMP significant at lags: {solar_sig_lags}")
print("\nAll figures saved to:", FIG_DIR)
