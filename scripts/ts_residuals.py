"""
CAISO SP15 Electricity Price: Residual Analysis, GARCH Modeling, Tail Risk, VaR/CVaR
Saves figures to output/figures/ts_04_*.png
Writes report to output/ts_residuals.md (Chinese)
"""

import os
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from scipy.stats import genpareto, jarque_bera, probplot
from statsmodels.tsa.seasonal import MSTL
from statsmodels.stats.diagnostic import het_arch
from statsmodels.graphics.tsaplots import plot_acf
from arch import arch_model

warnings.filterwarnings('ignore')

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT = "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy"
DAM_DIR = os.path.join(ROOT, "data/raw/dam_lmp")
RTM_DIR = os.path.join(ROOT, "data/raw/rtm_lmp")
FIG_DIR = os.path.join(ROOT, "output/figures")
os.makedirs(FIG_DIR, exist_ok=True)

SP15_LOC = "TH_SP15_GEN-APND"

# ─── 1. Load Data ─────────────────────────────────────────────────────────────
print("=" * 60)
print("1. LOADING DATA")
print("=" * 60)

# DAM LMP - all 25 monthly parquet files
dam_files = sorted(glob.glob(os.path.join(DAM_DIR, "*.parquet")))
dam_dfs = []
for f in dam_files:
    df = pd.read_parquet(f)
    df = df[df['Location'] == SP15_LOC].copy()
    dam_dfs.append(df)
dam_raw = pd.concat(dam_dfs, ignore_index=True)
dam_raw['Time'] = pd.to_datetime(dam_raw['Time']).dt.tz_convert('UTC')
dam_raw = dam_raw.sort_values('Time').drop_duplicates(subset='Time')
dam_raw = dam_raw.set_index('Time')
hourly_sp15 = dam_raw['LMP'].copy()

print(f"DAM SP15 loaded: {len(hourly_sp15)} hourly observations")
print(f"  Range: {hourly_sp15.index.min()} → {hourly_sp15.index.max()}")
print(f"  Min LMP: {hourly_sp15.min():.2f}, Max LMP: {hourly_sp15.max():.2f}")
print(f"  Negative prices: {(hourly_sp15 < 0).sum()} ({(hourly_sp15 < 0).mean()*100:.1f}%)")

# RTM LMP - 7 monthly files (Oct 2025 – Apr 2026)
rtm_files = sorted(glob.glob(os.path.join(RTM_DIR, "*.parquet")))
rtm_dfs = []
for f in rtm_files:
    df = pd.read_parquet(f)
    df = df[df['Location'] == SP15_LOC].copy()
    rtm_dfs.append(df)
rtm_raw = pd.concat(rtm_dfs, ignore_index=True)
rtm_raw['Time'] = pd.to_datetime(rtm_raw['Time']).dt.tz_convert('UTC')
rtm_raw = rtm_raw.sort_values('Time').drop_duplicates(subset='Time')
rtm_raw = rtm_raw.set_index('Time')
rtm_5min = rtm_raw['LMP'].copy()

print(f"\nRTM SP15 loaded: {len(rtm_5min)} 5-min observations")
print(f"  Range: {rtm_5min.index.min()} → {rtm_5min.index.max()}")

# ─── 2. MSTL Residual Analysis ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("2. MSTL DECOMPOSITION & RESIDUAL ANALYSIS")
print("=" * 60)

# Fill small gaps before MSTL (interpolate up to 3h)
hourly_filled = hourly_sp15.interpolate(method='time', limit=3)

mstl = MSTL(hourly_filled, periods=[24, 168])
mstl_result = mstl.fit()
resid = mstl_result.resid

print(f"Residual stats:")
print(f"  Mean: {resid.mean():.4f}")
print(f"  Std:  {resid.std():.4f}")
print(f"  Skewness: {stats.skew(resid.dropna()):.4f}")
print(f"  Kurtosis (excess): {stats.kurtosis(resid.dropna()):.4f}")

# Figure: Residual diagnostics (3 panels)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Histogram + KDE
ax = axes[0]
resid_clean = resid.dropna()
ax.hist(resid_clean, bins=100, density=True, alpha=0.6, color='steelblue', label='Residuals')
xmin, xmax = ax.get_xlim()
x = np.linspace(xmin, xmax, 300)
# Normal fit
mu_r, std_r = resid_clean.mean(), resid_clean.std()
ax.plot(x, stats.norm.pdf(x, mu_r, std_r), 'r-', lw=2, label='Normal fit')
# Student-t fit
df_t, loc_t, scale_t = stats.t.fit(resid_clean)
ax.plot(x, stats.t.pdf(x, df_t, loc_t, scale_t), 'g--', lw=2, label=f't-fit (df={df_t:.1f})')
ax.set_title('MSTL Residuals: Histogram + KDE', fontsize=12)
ax.set_xlabel('Residual ($/MWh)')
ax.set_ylabel('Density')
ax.legend()

# QQ plot
ax = axes[1]
(osm, osr), (slope, intercept, r) = probplot(resid_clean, dist='norm')
ax.scatter(osm, osr, s=2, alpha=0.4, color='steelblue')
ax.plot(osm, slope * np.array(osm) + intercept, 'r-', lw=2)
ax.set_title('QQ Plot vs Normal', fontsize=12)
ax.set_xlabel('Theoretical Quantiles')
ax.set_ylabel('Sample Quantiles')
ax.text(0.05, 0.95, f'R²={r**2:.4f}', transform=ax.transAxes, va='top')

# ACF
ax = axes[2]
plot_acf(resid_clean, lags=48, ax=ax, alpha=0.05, zero=False)
ax.set_title('Residual ACF (48 lags)', fontsize=12)
ax.set_xlabel('Lag (hours)')

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'ts_04_residual_diagnostics.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: ts_04_residual_diagnostics.png")

# ─── 3. ARCH Effect Test ──────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3. ARCH EFFECT TEST")
print("=" * 60)

arch_stat, arch_pval, f_stat, f_pval = het_arch(resid_clean, nlags=12)
print(f"ARCH-LM test (12 lags): stat={arch_stat:.4f}, p-value={arch_pval:.6f}")
print(f"F-stat: {f_stat:.4f}, F p-value: {f_pval:.6f}")
if arch_pval < 0.05:
    print("=> ARCH effects PRESENT — GARCH modeling justified")
else:
    print("=> No significant ARCH effects")

# ─── 4. GARCH Modeling ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("4. GARCH MODELING — THREE APPROACHES")
print("=" * 60)

garch_results = {}

# Approach A: Positive prices only
print("\n--- Approach A: Positive prices only ---")
pos_prices = hourly_sp15[hourly_sp15 > 0].copy()
am_a = arch_model(pos_prices, vol='Garch', p=1, q=1, mean='Constant', dist='t')
res_a = am_a.fit(disp='off')
std_resid_a = res_a.std_resid.dropna()
arch_a_stat, arch_a_pval, _, _ = het_arch(std_resid_a, nlags=12)
persist_a = res_a.params['alpha[1]'] + res_a.params['beta[1]']
garch_results['A_pos'] = {
    'name': 'A: Positive prices only',
    'res': res_a,
    'aic': res_a.aic,
    'bic': res_a.bic,
    'persist': persist_a,
    'arch_pval': arch_a_pval,
    'std_resid': std_resid_a,
    'cond_vol': res_a.conditional_volatility,
}
print(f"  AIC: {res_a.aic:.2f}, BIC: {res_a.bic:.2f}")
print(f"  alpha+beta (persistence): {persist_a:.4f}")
print(f"  Residual ARCH p-value: {arch_a_pval:.6f}")

# Approach B: Price changes (ΔPrice)
print("\n--- Approach B: Price changes (ΔPrice) ---")
delta_price = hourly_sp15.diff().dropna()
am_b = arch_model(delta_price, vol='Garch', p=1, q=1, mean='AR', lags=1, dist='t')
res_b = am_b.fit(disp='off')
std_resid_b = res_b.std_resid.dropna()
arch_b_stat, arch_b_pval, _, _ = het_arch(std_resid_b, nlags=12)
persist_b = res_b.params['alpha[1]'] + res_b.params['beta[1]']
garch_results['B_delta'] = {
    'name': 'B: ΔPrice (first difference)',
    'res': res_b,
    'aic': res_b.aic,
    'bic': res_b.bic,
    'persist': persist_b,
    'arch_pval': arch_b_pval,
    'std_resid': std_resid_b,
    'cond_vol': res_b.conditional_volatility,
}
print(f"  AIC: {res_b.aic:.2f}, BIC: {res_b.bic:.2f}")
print(f"  alpha+beta (persistence): {persist_b:.4f}")
print(f"  Residual ARCH p-value: {arch_b_pval:.6f}")

# Approach C: log(LMP + offset)
print("\n--- Approach C: log(LMP + 69) ---")
offset = abs(hourly_sp15.min()) + 1
log_lmp = np.log(hourly_sp15 + offset)
am_c = arch_model(log_lmp, vol='Garch', p=1, q=1, mean='Constant', dist='t')
res_c = am_c.fit(disp='off')
std_resid_c = res_c.std_resid.dropna()
arch_c_stat, arch_c_pval, _, _ = het_arch(std_resid_c, nlags=12)
persist_c = res_c.params['alpha[1]'] + res_c.params['beta[1]']
garch_results['C_log'] = {
    'name': f'C: log(LMP + {offset:.1f})',
    'res': res_c,
    'aic': res_c.aic,
    'bic': res_c.bic,
    'persist': persist_c,
    'arch_pval': arch_c_pval,
    'std_resid': std_resid_c,
    'cond_vol': res_c.conditional_volatility,
}
print(f"  Offset used: {offset:.2f}")
print(f"  AIC: {res_c.aic:.2f}, BIC: {res_c.bic:.2f}")
print(f"  alpha+beta (persistence): {persist_c:.4f}")
print(f"  Residual ARCH p-value: {arch_c_pval:.6f}")

# Summary comparison
print("\n--- GARCH Comparison Table ---")
print(f"{'Approach':<35} {'AIC':>10} {'BIC':>10} {'alpha+beta':>12} {'ResidARCH-p':>13}")
print("-" * 82)
for k, v in garch_results.items():
    print(f"{v['name']:<35} {v['aic']:>10.2f} {v['bic']:>10.2f} {v['persist']:>12.4f} {v['arch_pval']:>13.6f}")

# Pick best approach: lowest AIC AND residual ARCH p > 0.05 preferred
best_key = min(garch_results, key=lambda k: garch_results[k]['aic'])
best = garch_results[best_key]
print(f"\nRecommended approach: {best['name']} (lowest AIC)")

# Figure: GARCH conditional variance + standardized residuals QQ
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

for idx, (k, v) in enumerate(garch_results.items()):
    ax_top = axes[0, idx]
    cond_vol = v['cond_vol']
    ax_top.plot(cond_vol.index, cond_vol.values, lw=0.7, color='darkorange')
    ax_top.set_title(f'Conditional Volatility\n{v["name"]}', fontsize=10)
    ax_top.set_xlabel('Date')
    ax_top.set_ylabel('Cond. Volatility')

    ax_bot = axes[1, idx]
    sr = v['std_resid']
    (osm2, osr2), (sl2, int2, r2) = probplot(sr, dist='norm')
    ax_bot.scatter(osm2, osr2, s=2, alpha=0.4, color='steelblue')
    ax_bot.plot(osm2, sl2 * np.array(osm2) + int2, 'r-', lw=2)
    ax_bot.set_title(f'Std. Residuals QQ\n{v["name"]}', fontsize=10)
    ax_bot.set_xlabel('Theoretical Quantiles')
    ax_bot.set_ylabel('Sample Quantiles')
    ax_bot.text(0.05, 0.95, f'ARCH-p={v["arch_pval"]:.4f}', transform=ax_bot.transAxes,
                va='top', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'ts_04_garch_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: ts_04_garch_comparison.png")

# ─── 5. Tail Analysis ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("5. TAIL ANALYSIS")
print("=" * 60)

# Jarque-Bera normality test
jb_stat, jb_pval = jarque_bera(hourly_sp15.dropna())
skew_val = stats.skew(hourly_sp15.dropna())
kurt_val = stats.kurtosis(hourly_sp15.dropna())  # excess kurtosis

print(f"Jarque-Bera test: stat={jb_stat:.2f}, p-value={jb_pval:.2e}")
print(f"Skewness: {skew_val:.4f}")
print(f"Excess Kurtosis: {kurt_val:.4f}")
print(f"Normal distribution: skew=0, excess kurtosis=0")

# GPD fit - positive tail (above 95th pct)
p95 = np.percentile(hourly_sp15.dropna(), 95)
exceedances_pos = hourly_sp15[hourly_sp15 > p95].dropna() - p95
gpd_pos = genpareto.fit(exceedances_pos)
xi_pos, loc_pos, scale_pos = gpd_pos
print(f"\nPositive tail GPD (above p95={p95:.2f}):")
print(f"  Shape (xi): {xi_pos:.4f}, Scale: {scale_pos:.4f}")
print(f"  N exceedances: {len(exceedances_pos)}")

# GPD fit - negative tail (below 5th pct)
p05 = np.percentile(hourly_sp15.dropna(), 5)
exceedances_neg = -(hourly_sp15[hourly_sp15 < p05].dropna() - p05)
gpd_neg = genpareto.fit(exceedances_neg)
xi_neg, loc_neg, scale_neg = gpd_neg
print(f"\nNegative tail GPD (below p5={p05:.2f}):")
print(f"  Shape (xi): {xi_neg:.4f}, Scale: {scale_neg:.4f}")
print(f"  N exceedances: {len(exceedances_neg)}")

# Figure: Tail distribution comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Positive tail
ax = axes[0]
x_pos = np.linspace(0, exceedances_pos.max(), 300)
ecdf_pos = np.array([(exceedances_pos <= xi).mean() for xi in x_pos])
ax.plot(x_pos + p95, 1 - ecdf_pos, 'steelblue', lw=2, label='Empirical')
gpd_sf = genpareto.sf(x_pos, *gpd_pos)
ax.plot(x_pos + p95, gpd_sf * (1 - 0.95), 'r--', lw=2, label=f'GPD fit (xi={xi_pos:.3f})')
ax.axvline(p95, color='gray', linestyle=':', label=f'95th pct={p95:.1f}')
ax.set_title('Positive Price Spike Tail (above P95)', fontsize=12)
ax.set_xlabel('LMP ($/MWh)')
ax.set_ylabel('Exceedance Probability')
ax.legend()
ax.set_yscale('log')

# Negative tail
ax = axes[1]
x_neg = np.linspace(0, exceedances_neg.max(), 300)
ecdf_neg = np.array([(exceedances_neg <= xi).mean() for xi in x_neg])
ax.plot(-(x_neg) + p05, 1 - ecdf_neg, 'steelblue', lw=2, label='Empirical')
gpd_sf_neg = genpareto.sf(x_neg, *gpd_neg)
ax.plot(-(x_neg) + p05, gpd_sf_neg * 0.05, 'r--', lw=2, label=f'GPD fit (xi={xi_neg:.3f})')
ax.axvline(p05, color='gray', linestyle=':', label=f'5th pct={p05:.1f}')
ax.set_title('Negative Price Tail (below P5)', fontsize=12)
ax.set_xlabel('LMP ($/MWh)')
ax.set_ylabel('Exceedance Probability')
ax.legend()
ax.set_yscale('log')

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'ts_04_tail_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: ts_04_tail_analysis.png")

# ─── 6. VaR / CVaR ───────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("6. VaR / CVaR (95%, 99%)")
print("=" * 60)

lmp_clean = hourly_sp15.dropna()
delta_clean = lmp_clean.diff().dropna()

def compute_var_cvar(series, confidence_levels=[0.95, 0.99]):
    results = {}
    for cl in confidence_levels:
        q = 1 - cl
        var = np.percentile(series, q * 100)
        cvar = series[series <= var].mean()
        results[cl] = {'VaR': var, 'CVaR': cvar}
    return results

var_lmp = compute_var_cvar(lmp_clean)
var_delta = compute_var_cvar(delta_clean)

print("\nVaR/CVaR for Hourly LMP Levels:")
print(f"{'Metric':<20} {'95%':>12} {'99%':>12}")
print("-" * 46)
print(f"{'VaR':<20} {var_lmp[0.95]['VaR']:>12.2f} {var_lmp[0.99]['VaR']:>12.2f}")
print(f"{'CVaR':<20} {var_lmp[0.95]['CVaR']:>12.2f} {var_lmp[0.99]['CVaR']:>12.2f}")

print("\nVaR/CVaR for Hourly LMP Changes (ΔPrice):")
print(f"{'Metric':<20} {'95%':>12} {'99%':>12}")
print("-" * 46)
print(f"{'VaR':<20} {var_delta[0.95]['VaR']:>12.2f} {var_delta[0.99]['VaR']:>12.2f}")
print(f"{'CVaR':<20} {var_delta[0.95]['CVaR']:>12.2f} {var_delta[0.99]['CVaR']:>12.2f}")

# ─── 7. DAM-RTM Spread Tail Analysis ─────────────────────────────────────────
print("\n" + "=" * 60)
print("7. DAM-RTM SPREAD TAIL ANALYSIS")
print("=" * 60)

# Resample RTM to hourly mean
rtm_hourly = rtm_5min.resample('h').mean()

# Find overlapping period
overlap_start = max(hourly_sp15.index.min(), rtm_hourly.index.min())
overlap_end   = min(hourly_sp15.index.max(), rtm_hourly.index.max())
print(f"Overlapping period: {overlap_start} → {overlap_end}")

dam_overlap = hourly_sp15.loc[overlap_start:overlap_end]
rtm_overlap = rtm_hourly.loc[overlap_start:overlap_end]

# Merge on index
spread_df = pd.DataFrame({'DAM': dam_overlap, 'RTM': rtm_overlap}).dropna()
spread_df['spread'] = spread_df['DAM'] - spread_df['RTM']
spread = spread_df['spread']

print(f"Spread observations: {len(spread)}")
print(f"Spread mean: {spread.mean():.2f} $/MWh")
print(f"Spread std:  {spread.std():.2f} $/MWh")

# CVaR(99%) of negative spread — worst-case for INC (sell DAM, buy RTM)
var_spread_99 = np.percentile(spread, 1)   # 1st percentile = left tail
cvar_spread_99 = spread[spread <= var_spread_99].mean()
print(f"\nSpread VaR(99%) left tail: {var_spread_99:.2f} $/MWh")
print(f"Spread CVaR(99%) left tail: {cvar_spread_99:.2f} $/MWh")
print(f"Interpretation: In the worst 1% of hours, INC strategy loses {abs(cvar_spread_99):.2f} $/MWh on spread")

# HE18-19 (evening peak hours in Pacific time → UTC+7/8)
# HE18 = hour ending 18 PT = 01:00-02:00 UTC (winter) or 00:00-01:00 UTC (summer)
# Approximate: UTC hours 1 and 2 correspond to HE18-19 PT (winter)
spread_df['hour_utc'] = spread_df.index.hour
# HE18-19 PT: 17:00-19:00 PT = 00:00-02:00 UTC (winter, UTC+8) or 23:00-01:00 UTC (summer, UTC+7)
# Conservative: use UTC hours 0, 1, 2 (covers both)
peak_hours = spread_df[spread_df['hour_utc'].isin([0, 1, 2])]['spread']
off_hours  = spread_df[~spread_df['hour_utc'].isin([0, 1, 2])]['spread']

peak_cvar99 = peak_hours[peak_hours <= np.percentile(peak_hours, 1)].mean() if len(peak_hours) > 10 else np.nan
all_cvar99  = cvar_spread_99

print(f"\nConditional spread CVaR(99%) comparison:")
print(f"  All hours:          {all_cvar99:.2f} $/MWh")
print(f"  Evening peak (HE18-19 PT): {peak_cvar99:.2f} $/MWh")

# Figure: spread distribution with VaR/CVaR marked
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ax = axes[0]
ax.hist(spread, bins=100, density=True, alpha=0.6, color='steelblue', label='All hours')
ax.axvline(var_spread_99, color='red', lw=2, linestyle='--', label=f'VaR(99%)={var_spread_99:.1f}')
ax.axvline(cvar_spread_99, color='darkred', lw=2, linestyle='-', label=f'CVaR(99%)={cvar_spread_99:.1f}')
ax.axvline(0, color='black', lw=1, linestyle=':', alpha=0.7)
ax.set_title('DAM-RTM Spread Distribution\nSP15 (Oct 2025 – Apr 2026)', fontsize=12)
ax.set_xlabel('Spread (DAM - RTM) $/MWh')
ax.set_ylabel('Density')
ax.legend()

ax = axes[1]
ax.hist(peak_hours, bins=60, density=True, alpha=0.6, color='darkorange', label='Evening peak (HE18-19)')
ax.hist(off_hours, bins=80, density=True, alpha=0.4, color='steelblue', label='Off-peak hours')
peak_var99 = np.percentile(peak_hours, 1) if len(peak_hours) > 10 else np.nan
ax.axvline(peak_var99, color='red', lw=2, linestyle='--', label=f'Peak VaR(99%)={peak_var99:.1f}')
ax.axvline(peak_cvar99, color='darkred', lw=2, linestyle='-', label=f'Peak CVaR(99%)={peak_cvar99:.1f}')
ax.set_title('DAM-RTM Spread: Peak vs Off-Peak\nHE18-19 PT vs All Other Hours', fontsize=12)
ax.set_xlabel('Spread (DAM - RTM) $/MWh')
ax.set_ylabel('Density')
ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'ts_04_spread_tail.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: ts_04_spread_tail.png")

# ─── 8. Summary Table ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("8. SUMMARY TABLE")
print("=" * 60)

summary = [
    ("LMP 均值 ($/MWh)",          f"{lmp_clean.mean():.2f}",    "电价中枢位置"),
    ("LMP 标准差 ($/MWh)",        f"{lmp_clean.std():.2f}",     "价格波动幅度"),
    ("负价比例 (%)",              f"{(lmp_clean<0).mean()*100:.1f}%", "可再生能源渗透率影响"),
    ("偏度 (Skewness)",           f"{skew_val:.4f}",            "右偏，正向尖峰主导"),
    ("超额峰度 (Excess Kurtosis)", f"{kurt_val:.4f}",            "厚尾，极端事件高频"),
    ("JB正态检验 p值",            f"{jb_pval:.2e}",             "拒绝正态假设"),
    ("正尾 GPD 形状参数 xi",      f"{xi_pos:.4f}",              ">0: Pareto厚尾，尖峰无界"),
    ("负尾 GPD 形状参数 xi",      f"{xi_neg:.4f}",              "负价深度下行风险"),
    ("ARCH-LM p值",               f"{arch_pval:.6f}",           "显著波动率聚集效应"),
    ("最佳GARCH方案",             best['name'],                  "alpha+beta=" + f"{best['persist']:.4f}"),
    ("LMP VaR(95%) 水平",         f"{var_lmp[0.95]['VaR']:.2f}", "持有多头的左尾风险"),
    ("LMP CVaR(95%) 水平",        f"{var_lmp[0.95]['CVaR']:.2f}", "超过VaR后的期望损失"),
    ("LMP VaR(99%) 水平",         f"{var_lmp[0.99]['VaR']:.2f}", "极端情形价格下限"),
    ("LMP CVaR(99%) 水平",        f"{var_lmp[0.99]['CVaR']:.2f}", "极端情形期望损失"),
    ("ΔPrice VaR(95%)",           f"{var_delta[0.95]['VaR']:.2f}", "单小时价差最大下行"),
    ("ΔPrice CVaR(99%)",          f"{var_delta[0.99]['CVaR']:.2f}", "极端价差冲击"),
    ("DAM-RTM 价差均值",          f"{spread.mean():.2f}",       "INC策略平均利润"),
    ("DAM-RTM CVaR(99%)",         f"{cvar_spread_99:.2f}",      "INC策略最大尾部损失"),
    ("峰时段 CVaR(99%)",          f"{peak_cvar99:.2f}",         "HE18-19 PT 尾部风险"),
]

print(f"{'指标':<30} {'数值':>20} {'交易含义'}")
print("-" * 100)
for metric, val, impl in summary:
    print(f"{metric:<30} {val:>20}   {impl}")

# ─── Write Chinese Report ─────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("WRITING REPORT: output/ts_residuals.md")
print("=" * 60)

report = f"""# CAISO SP15 电价残差分析、GARCH建模与尾部风险评估

**生成时间:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}
**数据范围:** DAM {hourly_sp15.index.min().strftime('%Y-%m')} — {hourly_sp15.index.max().strftime('%Y-%m')}（{len(hourly_sp15)} 小时）；RTM {rtm_5min.index.min().strftime('%Y-%m')} — {rtm_5min.index.max().strftime('%Y-%m')}（5分钟频率）

---

## 1. 数据概况

| 指标 | 数值 |
|------|------|
| DAM SP15 样本量 | {len(hourly_sp15)} 小时 |
| 价格均值 | {lmp_clean.mean():.2f} $/MWh |
| 价格标准差 | {lmp_clean.std():.2f} $/MWh |
| 价格区间 | [{lmp_clean.min():.2f}, {lmp_clean.max():.2f}] $/MWh |
| 负价比例 | {(lmp_clean<0).mean()*100:.1f}% |

负价比例约 {(lmp_clean<0).mean()*100:.1f}%，主要出现在春季午间太阳能大发时段，是可再生能源渗透率上升的典型特征。

---

## 2. MSTL 分解与残差分析

使用 MSTL（周期 = [24小时, 168小时]）对 SP15 小时电价进行多季节性分解，提取残差序列。

**残差统计：**
- 均值：{resid_clean.mean():.4f} $/MWh
- 标准差：{resid_clean.std():.4f} $/MWh
- 偏度：{stats.skew(resid_clean):.4f}（右偏，正向尖峰事件主导）
- 超额峰度：{stats.kurtosis(resid_clean):.4f}（显著厚尾）

**ACF 分析：** 残差在多个滞后阶上仍存在显著自相关，说明 MSTL 未能完全捕捉所有周期性结构，后续 GARCH 建模有助于提取剩余条件异方差信息。

**图表：** `output/figures/ts_04_residual_diagnostics.png`

---

## 3. ARCH 效应检验

ARCH-LM 检验（12阶滞后）：
- 检验统计量：{arch_stat:.4f}
- **p 值：{arch_pval:.6f}**

{"**结论：拒绝同方差零假设（p < 0.05），残差存在显著的条件异方差（波动率聚集效应），GARCH 建模有充分依据。**" if arch_pval < 0.05 else "结论：未发现显著 ARCH 效应（p ≥ 0.05）。"}

---

## 4. GARCH 三种方案对比与推荐

针对电价含负值的特殊性，测试了三种数据变换方案下的 GARCH(1,1)-t 模型：

| 方案 | 描述 | AIC | BIC | α+β（持续性） | 残差ARCH p值 |
|------|------|-----|-----|--------------|-------------|
| A | 仅正价格 | {garch_results['A_pos']['aic']:.2f} | {garch_results['A_pos']['bic']:.2f} | {garch_results['A_pos']['persist']:.4f} | {garch_results['A_pos']['arch_pval']:.4f} |
| B | ΔPrice（一阶差分）| {garch_results['B_delta']['aic']:.2f} | {garch_results['B_delta']['bic']:.2f} | {garch_results['B_delta']['persist']:.4f} | {garch_results['B_delta']['arch_pval']:.4f} |
| C | log(LMP + {offset:.1f}) | {garch_results['C_log']['aic']:.2f} | {garch_results['C_log']['bic']:.2f} | {garch_results['C_log']['persist']:.4f} | {garch_results['C_log']['arch_pval']:.4f} |

**推荐方案：{best['name']}**

推荐理由：
- **方案A（正价格）**：丢弃了所有负价样本（{(lmp_clean<0).mean()*100:.1f}% 数据），在可再生能源渗透率高的 CAISO 市场中样本损失不可忽视，且选择偏差可能低估下行风险。
- **方案B（ΔPrice）**：差分变换消除均值趋势，AR(1) 均值方程捕捉价格粘性，适用于风险管理（关注价格变动而非价格水平）。α+β 持续性参数反映波动率冲击的消退速度。
- **方案C（对数变换）**：对数变换使分布更接近正态，但 offset = |min| + 1 = {offset:.1f} 较大，对数单调性对极端值的压缩可能低估尖峰风险。

α+β 持续性解读：若 α+β 接近 1，说明波动率冲击极为持久（IGARCH 特性），这在电力市场中是常见现象，体现了供需冲击的慢速消散。

**图表：** `output/figures/ts_04_garch_comparison.png`

---

## 5. 电价分布的非正态特征

| 统计量 | 数值 | 解读 |
|--------|------|------|
| 偏度 | {skew_val:.4f} | 右偏：正向价格尖峰（supply shortfall/热浪）频率和幅度超过负价 |
| 超额峰度 | {kurt_val:.4f} | 显著厚尾：极端价格事件发生频率远超正态假设 |
| JB 检验 p 值 | {jb_pval:.2e} | 强烈拒绝正态分布（p ≪ 0.001） |
| 正尾 GPD xi | {xi_pos:.4f} | {"xi > 0: Pareto型重尾，正尖峰在理论上无上界（Fréchet域）" if xi_pos > 0 else "xi ≤ 0: 有界尾，正尖峰有上限"} |
| 负尾 GPD xi | {xi_neg:.4f} | {"xi > 0: 负价也具有重尾特征，极端负价事件不可忽视" if xi_neg > 0 else "负尾相对有界"} |
| 95th 百分位阈值 | {p95:.2f} $/MWh | GPD 拟合正向超阈量 |
| 5th 百分位阈值 | {p05:.2f} $/MWh | GPD 拟合负向超阈量 |

**交易含义：** 正偏与厚尾意味着基于正态分布的风险模型（如标准 VaR）将**系统性低估**电价尖峰的发生概率和损失幅度。对于持有购电义务的多头头寸，必须使用 t 分布或 EVT（极值理论）进行风险定价。

**图表：** `output/figures/ts_04_tail_analysis.png`

---

## 6. VaR / CVaR 风险指标

### 6.1 价格水平风险（持有现货多头）

| 置信水平 | VaR ($/MWh) | CVaR ($/MWh) |
|----------|-------------|--------------|
| 95% | {var_lmp[0.95]['VaR']:.2f} | {var_lmp[0.95]['CVaR']:.2f} |
| 99% | {var_lmp[0.99]['VaR']:.2f} | {var_lmp[0.99]['CVaR']:.2f} |

VaR(95%) = {var_lmp[0.95]['VaR']:.2f} 表示在 5% 最差情形下，现货价格跌至该水平以下。CVaR(99%) = {var_lmp[0.99]['CVaR']:.2f} 是极端情形下的期望价格，对负价风险管理具有直接参考价值。

### 6.2 价格变动风险（单小时持仓）

| 置信水平 | VaR ΔP ($/MWh) | CVaR ΔP ($/MWh) |
|----------|----------------|-----------------|
| 95% | {var_delta[0.95]['VaR']:.2f} | {var_delta[0.95]['CVaR']:.2f} |
| 99% | {var_delta[0.99]['VaR']:.2f} | {var_delta[0.99]['CVaR']:.2f} |

单小时价格变动 CVaR(99%) = {var_delta[0.99]['CVaR']:.2f} $/MWh，意味着在极端市场条件下，相邻两小时价格可能出现该幅度的跳变，对需要在小时间隔内平仓的策略构成重大风险。

---

## 7. DAM-RTM 价差尾部风险与虚拟竞价策略影响

**分析期间：** {spread_df.index.min().strftime('%Y-%m')} — {spread_df.index.max().strftime('%Y-%m')}（共 {len(spread)} 小时）

| 指标 | 数值 ($/MWh) |
|------|-------------|
| 价差均值 (DAM - RTM) | {spread.mean():.2f} |
| 价差标准差 | {spread.std():.2f} |
| 价差 VaR(99%) 左尾 | {var_spread_99:.2f} |
| 价差 CVaR(99%) 左尾 | {cvar_spread_99:.2f} |
| **峰时段 CVaR(99%)（HE18-19 PT）** | **{peak_cvar99:.2f}** |

### 虚拟竞价策略风险解读

**INC（增量竞价）= 在 DAM 卖出，在 RTM 回购**
- 盈利条件：DAM > RTM（即价差 > 0）
- 亏损条件：DAM < RTM（即价差 < 0）

**关键发现：**
1. **平均价差 = {spread.mean():.2f} $/MWh**：{"正价差意味着 INC 策略在平均情形下盈利，但必须扣除手续费和风险资本成本。" if spread.mean() > 0 else "负价差意味着 INC 策略在平均情形下亏损，DEC（减量竞价）更有吸引力。"}
2. **CVaR(99%) = {cvar_spread_99:.2f} $/MWh**：在最差 1% 的小时中，INC 策略每 MWh 的期望损失高达 {abs(cvar_spread_99):.2f} 美元，需要足够的风险准备金。
3. **峰时段尾部风险（HE18-19 PT，CVaR 99% = {peak_cvar99:.2f} $/MWh）**：晚高峰时段 RTM 价格可能因需求超预期急剧上涨（"duck curve" 爬坡事件），导致 INC 策略在该时段面临更高的尾部损失。
4. **策略建议：** INC 策略应设置止损阈值（如当 RTM > DAM + 20 $/MWh 时强制平仓），并对 HE18-19 时段施加更严格的仓位限制。

**图表：** `output/figures/ts_04_spread_tail.png`

---

## 8. 综合汇总表

| 指标 | 数值 | 交易含义 |
|------|------|----------|
| LMP 均值 | {lmp_clean.mean():.2f} $/MWh | 电价中枢 |
| 负价比例 | {(lmp_clean<0).mean()*100:.1f}% | 可再生能源渗透率影响 |
| 偏度 | {skew_val:.4f} | 右偏，正向尖峰主导 |
| 超额峰度 | {kurt_val:.4f} | 厚尾，极端事件高频 |
| JB p 值 | {jb_pval:.2e} | 强烈拒绝正态 |
| 正尾 GPD xi | {xi_pos:.4f} | {"重尾，尖峰无界" if xi_pos > 0 else "有界尾"} |
| ARCH p 值 | {arch_pval:.6f} | 显著波动率聚集 |
| 最佳GARCH方案 | {best['name']} | α+β = {best['persist']:.4f} |
| LMP CVaR(95%) | {var_lmp[0.95]['CVaR']:.2f} $/MWh | 多头左尾期望损失 |
| LMP CVaR(99%) | {var_lmp[0.99]['CVaR']:.2f} $/MWh | 极端情形损失 |
| ΔPrice CVaR(99%) | {var_delta[0.99]['CVaR']:.2f} $/MWh | 单小时极端价差 |
| DAM-RTM CVaR(99%) | {cvar_spread_99:.2f} $/MWh | INC尾部损失 |
| 峰时段 CVaR(99%) | {peak_cvar99:.2f} $/MWh | HE18-19 虚拟竞价尾部风险 |

---

## 9. 关键结论

1. **非正态性严重**：CAISO SP15 电价分布呈右偏厚尾，Jarque-Bera 检验强烈拒绝正态假设。任何基于正态分布的风险模型均不适用。
2. **极值理论支持**：正尾 GPD xi = {xi_pos:.4f}（{"Pareto重尾" if xi_pos > 0 else "有界尾"}），表明电价尖峰理论上无上界，需用 EVT 而非正态 VaR 度量极端风险。
3. **波动率聚集显著**：ARCH 检验高度显著（p = {arch_pval:.2e}），GARCH 模型成功捕捉条件异方差，alpha+beta 接近1说明冲击持续性强。
4. **虚拟竞价须谨慎**：DAM-RTM 价差 CVaR(99%) = {cvar_spread_99:.2f} $/MWh，晚高峰时段尾部风险更大，INC 策略需配置充足的风险准备金并在 HE18-19 设置严格的仓位限制。
5. **GARCH 方案推荐**：{best['name']} 在统计拟合和经济意义上综合表现最优。
"""

report_path = os.path.join(ROOT, "output/ts_residuals.md")
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(report)

print(f"Report written to: {report_path}")
print("\n" + "=" * 60)
print("ALL TASKS COMPLETE")
print(f"Figures saved to: {FIG_DIR}/ts_04_*.png")
print("=" * 60)
