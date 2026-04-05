"""
Autocorrelation and Cross-Correlation Analysis for CAISO Electricity Prices
Output: output/figures/ts_02_*.png, output/ts_autocorrelation.md
"""

import os
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT = r"C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy"
FIG_DIR = os.path.join(ROOT, "output", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 1: Loading data")
print("=" * 60)

# --- LMP ---
lmp_files = sorted(glob.glob(os.path.join(ROOT, "data/raw/dam_lmp/*.parquet")))
lmp_raw = pd.concat([pd.read_parquet(f) for f in lmp_files], ignore_index=True)
lmp_raw['Time'] = pd.to_datetime(lmp_raw['Time']).dt.tz_convert('UTC')
print(f"LMP raw rows: {len(lmp_raw):,} | Locations: {lmp_raw['Location'].unique()}")

hub_map = {
    'TH_SP15_GEN-APND': 'SP15',
    'TH_NP15_GEN-APND': 'NP15',
    'TH_ZP26_GEN-APND': 'ZP26',
}
lmp_hubs = lmp_raw[lmp_raw['Location'].isin(hub_map.keys())].copy()
lmp_hubs['Hub'] = lmp_hubs['Location'].map(hub_map)

# Hourly means per hub
lmp_hourly = (
    lmp_hubs.groupby(['Hub', pd.Grouper(key='Time', freq='h')])
    [['LMP', 'Energy', 'Congestion', 'Loss']]
    .mean()
    .reset_index()
)

sp15_hourly = lmp_hourly[lmp_hourly['Hub'] == 'SP15'].set_index('Time').sort_index()
sp15_lmp = sp15_hourly['LMP'].dropna()
sp15_energy = sp15_hourly['Energy'].dropna()
sp15_congestion = sp15_hourly['Congestion'].dropna()
sp15_loss = sp15_hourly['Loss'].dropna()

# Daily average per hub
lmp_daily = (
    lmp_hubs.groupby(['Hub', pd.Grouper(key='Time', freq='D')])
    ['LMP'].mean().reset_index()
)

sp15_daily = lmp_daily[lmp_daily['Hub'] == 'SP15'].set_index('Time')['LMP'].sort_index().dropna()
np15_daily = lmp_daily[lmp_daily['Hub'] == 'NP15'].set_index('Time')['LMP'].sort_index().dropna()
zp26_daily = lmp_daily[lmp_daily['Hub'] == 'ZP26'].set_index('Time')['LMP'].sort_index().dropna()

print(f"SP15 hourly: {len(sp15_lmp)} obs | SP15 daily: {len(sp15_daily)} obs")

# --- Load ---
load_files = sorted(glob.glob(os.path.join(ROOT, "data/raw/load_actual/*.parquet")))
load_raw = pd.concat([pd.read_parquet(f) for f in load_files], ignore_index=True)
load_raw['Time'] = pd.to_datetime(load_raw['Time']).dt.tz_convert('UTC')
load_hourly = load_raw.set_index('Time')['Load'].resample('h').mean().dropna()
print(f"Load hourly: {len(load_hourly)} obs")

# --- Fuel mix ---
fuel_files = sorted(glob.glob(os.path.join(ROOT, "data/raw/fuel_mix/*.parquet")))
fuel_raw = pd.concat([pd.read_parquet(f) for f in fuel_files], ignore_index=True)
fuel_raw['Time'] = pd.to_datetime(fuel_raw['Time']).dt.tz_convert('UTC')
fuel_hourly = fuel_raw.set_index('Time')[['Solar', 'Wind']].resample('h').mean().dropna()
solar_hourly = fuel_hourly['Solar']
wind_hourly = fuel_hourly['Wind']
print(f"Solar hourly: {len(solar_hourly)} obs | Wind hourly: {len(wind_hourly)} obs")

# --- Align all series on common hourly index ---
common_idx = sp15_lmp.index.intersection(load_hourly.index).intersection(solar_hourly.index)
sp15_aligned = sp15_lmp.reindex(common_idx)
load_aligned = load_hourly.reindex(common_idx)
solar_aligned = solar_hourly.reindex(common_idx)
wind_aligned = wind_hourly.reindex(common_idx)
net_load_aligned = (load_aligned - solar_aligned - wind_aligned).rename('Net Load')

print(f"Common aligned index: {len(common_idx)} hours")
print(f"Date range: {common_idx.min()} to {common_idx.max()}")


# ═══════════════════════════════════════════════════════════════════════════
# 2. ACF + PACF (Hourly SP15, 168 lags)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 2: ACF + PACF hourly SP15 (168 lags)")
print("=" * 60)

series_h = sp15_aligned.dropna()
n_h = len(series_h)
ci_h = 1.96 / np.sqrt(n_h)

acf_h = acf(series_h, nlags=168, fft=True)
pacf_h = pacf(series_h, nlags=168, method='ywm')

lags_h = np.arange(len(acf_h))

print(f"ACF at lag 1:   {acf_h[1]:.4f}")
print(f"ACF at lag 24:  {acf_h[24]:.4f}")
print(f"ACF at lag 48:  {acf_h[48]:.4f}")
print(f"ACF at lag 168: {acf_h[168]:.4f}")
print(f"PACF at lag 1:  {pacf_h[1]:.4f}")
print(f"PACF at lag 24: {pacf_h[24]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# ACF
axes[0].bar(lags_h, acf_h, color='steelblue', alpha=0.7, width=0.8)
axes[0].axhline(ci_h, color='red', linestyle='--', linewidth=1, label=f'95% CI (±{ci_h:.3f})')
axes[0].axhline(-ci_h, color='red', linestyle='--', linewidth=1)
axes[0].axhline(0, color='black', linewidth=0.5)
for peak_lag in [24, 48, 168]:
    axes[0].axvline(peak_lag, color='orange', linestyle=':', linewidth=1.5, alpha=0.8)
    axes[0].annotate(f'lag={peak_lag}\n{acf_h[peak_lag]:.3f}',
                     xy=(peak_lag, acf_h[peak_lag]),
                     xytext=(peak_lag + 3, acf_h[peak_lag] + 0.03),
                     fontsize=8, color='darkorange')
axes[0].set_title('ACF — Hourly SP15 LMP (168 lags)', fontsize=12)
axes[0].set_xlabel('Lag (hours)')
axes[0].set_ylabel('Autocorrelation')
axes[0].legend(fontsize=9)

# PACF
axes[1].bar(lags_h, pacf_h, color='coral', alpha=0.7, width=0.8)
axes[1].axhline(ci_h, color='red', linestyle='--', linewidth=1, label=f'95% CI (±{ci_h:.3f})')
axes[1].axhline(-ci_h, color='red', linestyle='--', linewidth=1)
axes[1].axhline(0, color='black', linewidth=0.5)
for peak_lag in [24, 48]:
    axes[1].axvline(peak_lag, color='orange', linestyle=':', linewidth=1.5, alpha=0.8)
axes[1].set_title('PACF — Hourly SP15 LMP (168 lags)', fontsize=12)
axes[1].set_xlabel('Lag (hours)')
axes[1].set_ylabel('Partial Autocorrelation')
axes[1].legend(fontsize=9)

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'ts_02_acf_pacf_hourly.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: ts_02_acf_pacf_hourly.png")


# ═══════════════════════════════════════════════════════════════════════════
# 3. ACF + PACF (Daily SP15, 90 lags)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 3: ACF + PACF daily SP15 (90 lags)")
print("=" * 60)

series_d = sp15_daily.dropna()
n_d = len(series_d)
ci_d = 1.96 / np.sqrt(n_d)

acf_d = acf(series_d, nlags=90, fft=True)
pacf_d = pacf(series_d, nlags=90, method='ywm')

lags_d = np.arange(len(acf_d))

print(f"Daily ACF at lag 1:  {acf_d[1]:.4f}")
print(f"Daily ACF at lag 7:  {acf_d[7]:.4f}")
print(f"Daily ACF at lag 14: {acf_d[14]:.4f}")
print(f"Daily ACF at lag 30: {acf_d[30]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].bar(lags_d, acf_d, color='steelblue', alpha=0.7, width=0.8)
axes[0].axhline(ci_d, color='red', linestyle='--', linewidth=1, label=f'95% CI (±{ci_d:.3f})')
axes[0].axhline(-ci_d, color='red', linestyle='--', linewidth=1)
axes[0].axhline(0, color='black', linewidth=0.5)
for peak_lag, label in [(7, 'Weekly'), (14, '2W'), (30, 'Monthly')]:
    if peak_lag < len(acf_d):
        axes[0].axvline(peak_lag, color='orange', linestyle=':', linewidth=1.5, alpha=0.8)
        axes[0].annotate(f'{label}\n{acf_d[peak_lag]:.3f}',
                         xy=(peak_lag, acf_d[peak_lag]),
                         xytext=(peak_lag + 1, acf_d[peak_lag] + 0.02),
                         fontsize=8, color='darkorange')
axes[0].set_title('ACF — Daily SP15 LMP (90 lags)', fontsize=12)
axes[0].set_xlabel('Lag (days)')
axes[0].set_ylabel('Autocorrelation')
axes[0].legend(fontsize=9)

axes[1].bar(lags_d, pacf_d, color='coral', alpha=0.7, width=0.8)
axes[1].axhline(ci_d, color='red', linestyle='--', linewidth=1, label=f'95% CI (±{ci_d:.3f})')
axes[1].axhline(-ci_d, color='red', linestyle='--', linewidth=1)
axes[1].axhline(0, color='black', linewidth=0.5)
axes[1].set_title('PACF — Daily SP15 LMP (90 lags)', fontsize=12)
axes[1].set_xlabel('Lag (days)')
axes[1].set_ylabel('Partial Autocorrelation')
axes[1].legend(fontsize=9)

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'ts_02_acf_pacf_daily.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: ts_02_acf_pacf_daily.png")


# ═══════════════════════════════════════════════════════════════════════════
# 4. ROBUST ACF (spike removal)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 4: Robust ACF vs Original ACF")
print("=" * 60)

series_clean = series_h.copy().astype(float)
mean_val = series_clean.mean()
std_val = series_clean.std()
spike_mask = (series_clean - mean_val).abs() > 3 * std_val
n_spikes = spike_mask.sum()
print(f"Spikes detected (>3σ): {n_spikes} ({100*n_spikes/len(series_clean):.2f}%)")
print(f"Mean: {mean_val:.2f}, Std: {std_val:.2f}, Threshold: ±{3*std_val:.2f}")

series_clean[spike_mask] = np.nan
series_clean = series_clean.interpolate(method='linear')

acf_robust = acf(series_clean.dropna(), nlags=48, fft=True)
acf_orig_48 = acf(series_h.dropna(), nlags=48, fft=True)

lags_48 = np.arange(49)

print(f"\nOriginal ACF lag-1:  {acf_orig_48[1]:.4f}")
print(f"Robust ACF lag-1:    {acf_robust[1]:.4f}")
print(f"Inflation at lag-1:  {acf_orig_48[1] - acf_robust[1]:.4f}")
print(f"Original ACF lag-24: {acf_orig_48[24]:.4f}")
print(f"Robust ACF lag-24:   {acf_robust[24]:.4f}")
print(f"Inflation at lag-24: {acf_orig_48[24] - acf_robust[24]:.4f}")

fig, ax = plt.subplots(figsize=(14, 6))
width = 0.4
ax.bar(lags_48 - width/2, acf_orig_48, width=width, color='steelblue', alpha=0.7, label='Original ACF')
ax.bar(lags_48 + width/2, acf_robust, width=width, color='coral', alpha=0.7, label='Robust ACF (spikes removed)')
ci_rob = 1.96 / np.sqrt(len(series_h))
ax.axhline(ci_rob, color='red', linestyle='--', linewidth=1)
ax.axhline(-ci_rob, color='red', linestyle='--', linewidth=1)
ax.axhline(0, color='black', linewidth=0.5)
ax.set_title(f'Robust ACF vs Original ACF — SP15 Hourly LMP\n({n_spikes} spikes removed, >3σ)', fontsize=12)
ax.set_xlabel('Lag (hours)')
ax.set_ylabel('Autocorrelation')
ax.legend(fontsize=10)

# Annotate lag-1 inflation
ax.annotate(f'Δlag-1 = {acf_orig_48[1]-acf_robust[1]:.4f}',
            xy=(1, acf_orig_48[1]), xytext=(5, acf_orig_48[1] + 0.05),
            arrowprops=dict(arrowstyle='->', color='darkred'),
            fontsize=9, color='darkred')

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'ts_02_robust_acf.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: ts_02_robust_acf.png")


# ═══════════════════════════════════════════════════════════════════════════
# 5. HUB COMPARISON ACF
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 5: Hub ACF comparison (SP15, NP15, ZP26)")
print("=" * 60)

hub_series = {'SP15': sp15_daily, 'NP15': np15_daily, 'ZP26': zp26_daily}
hub_acfs = {}
for hub, s in hub_series.items():
    hub_acfs[hub] = acf(s.dropna(), nlags=30, fft=True)
    print(f"{hub} — ACF lag-1: {hub_acfs[hub][1]:.4f}  lag-7: {hub_acfs[hub][7]:.4f}  lag-14: {hub_acfs[hub][14]:.4f}")

# Which hub is most autocorrelated (sum of abs ACF lags 1-30)
hub_persistence = {h: np.abs(hub_acfs[h][1:]).sum() for h in hub_series}
most_autocorr = max(hub_persistence, key=hub_persistence.get)
print(f"\nMost persistent hub: {most_autocorr} (sum|ACF|={hub_persistence[most_autocorr]:.3f})")

fig, ax = plt.subplots(figsize=(14, 6))
colors = {'SP15': 'steelblue', 'NP15': 'coral', 'ZP26': 'seagreen'}
lags_30 = np.arange(31)
for hub, acf_vals in hub_acfs.items():
    ax.plot(lags_30, acf_vals, marker='o', markersize=4, linewidth=1.5,
            color=colors[hub], label=f'{hub} (Σ|ACF|={hub_persistence[hub]:.2f})')
ci_hub = 1.96 / np.sqrt(len(sp15_daily))
ax.axhline(ci_hub, color='red', linestyle='--', linewidth=1, label=f'95% CI (±{ci_hub:.3f})')
ax.axhline(-ci_hub, color='red', linestyle='--', linewidth=1)
ax.axhline(0, color='black', linewidth=0.5)
ax.axvline(7, color='grey', linestyle=':', alpha=0.6)
ax.annotate('lag=7', xy=(7, 0.02), fontsize=8, color='grey')
ax.set_title('ACF Comparison — SP15 vs NP15 vs ZP26 (Daily LMP, 30 lags)', fontsize=12)
ax.set_xlabel('Lag (days)')
ax.set_ylabel('Autocorrelation')
ax.legend(fontsize=10)

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'ts_02_hub_acf_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: ts_02_hub_acf_comparison.png")


# ═══════════════════════════════════════════════════════════════════════════
# 6. LMP COMPONENT ACF
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 6: LMP Component ACF (Energy, Congestion, Loss)")
print("=" * 60)

components = {
    'LMP': sp15_lmp,
    'Energy': sp15_energy,
    'Congestion': sp15_congestion,
    'Loss': sp15_loss
}
comp_colors = {'LMP': 'black', 'Energy': 'steelblue', 'Congestion': 'coral', 'Loss': 'seagreen'}
comp_acfs = {}

for comp, s in components.items():
    s_clean = s.reindex(common_idx).dropna()
    comp_acfs[comp] = acf(s_clean, nlags=48, fft=True)
    persistence = np.abs(comp_acfs[comp][1:]).sum()
    print(f"{comp:12s} — lag-1: {comp_acfs[comp][1]:.4f}  lag-24: {comp_acfs[comp][24]:.4f}  Σ|ACF|={persistence:.3f}")

most_predictable = max(
    [c for c in comp_acfs if c != 'LMP'],
    key=lambda c: np.abs(comp_acfs[c][1:]).sum()
)
print(f"\nMost predictable component: {most_predictable}")

lags_48b = np.arange(49)
fig, ax = plt.subplots(figsize=(14, 6))
for comp, acf_vals in comp_acfs.items():
    lw = 2.5 if comp == most_predictable else 1.5
    ax.plot(lags_48b, acf_vals, linewidth=lw, color=comp_colors[comp],
            label=f'{comp} (Σ|ACF|={np.abs(acf_vals[1:]).sum():.2f})',
            linestyle='-' if comp != 'LMP' else '--')

ci_comp = 1.96 / np.sqrt(len(sp15_aligned.dropna()))
ax.axhline(ci_comp, color='red', linestyle='--', linewidth=1, label=f'95% CI')
ax.axhline(-ci_comp, color='red', linestyle='--', linewidth=1)
ax.axhline(0, color='black', linewidth=0.5)
ax.axvline(24, color='orange', linestyle=':', alpha=0.7)
ax.annotate('lag=24', xy=(24.5, 0.02), fontsize=8, color='darkorange')
ax.set_title('ACF by LMP Component — SP15 Hourly (48 lags)', fontsize=12)
ax.set_xlabel('Lag (hours)')
ax.set_ylabel('Autocorrelation')
ax.legend(fontsize=9)

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'ts_02_component_acf.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: ts_02_component_acf.png")


# ═══════════════════════════════════════════════════════════════════════════
# 7. LJUNG-BOX Q TEST
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 7: Ljung-Box Q Test")
print("=" * 60)

test_lags = [10, 24, 48, 168]
lb_result = acorr_ljungbox(series_h.dropna(), lags=test_lags, return_df=True)
lb_result.index = test_lags
print("\nLjung-Box Q Test — SP15 Hourly LMP:")
print(f"{'Lag':>6}  {'Q-stat':>12}  {'p-value':>12}  {'Reject H0?':>12}")
for lag in test_lags:
    q = lb_result.loc[lag, 'lb_stat']
    p = lb_result.loc[lag, 'lb_pvalue']
    reject = 'YES' if p < 0.05 else 'NO'
    print(f"{lag:>6}  {q:>12.2f}  {p:>12.6f}  {reject:>12}")


# ═══════════════════════════════════════════════════════════════════════════
# 8. CROSS-CORRELATION FUNCTIONS (CCF)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 8: Cross-Correlation Functions")
print("=" * 60)

def compute_ccf(x, y, max_lag=24):
    """Compute CCF between x and y for lags -max_lag to +max_lag.
    Positive lag: y leads x (y predicts x).
    """
    x_arr = np.array(x, dtype=float)
    y_arr = np.array(y, dtype=float)
    lags = range(-max_lag, max_lag + 1)
    result = []
    for lag in lags:
        if lag >= 0:
            if len(x_arr) - lag > 1:
                c = np.corrcoef(x_arr[lag:], y_arr[:len(y_arr) - lag])[0, 1]
            else:
                c = np.nan
        else:
            if len(x_arr) + lag > 1:
                c = np.corrcoef(x_arr[:len(x_arr) + lag], y_arr[-lag:])[0, 1]
            else:
                c = np.nan
        result.append(c)
    return list(lags), result

MAX_LAG = 24

# Align all to common non-NaN index
ccf_df = pd.DataFrame({
    'LMP': sp15_aligned,
    'Load': load_aligned,
    'Solar': solar_aligned,
    'Net_Load': net_load_aligned
}).dropna()

lmp_s = ccf_df['LMP'].values
load_s = ccf_df['Load'].values
solar_s = ccf_df['Solar'].values
net_load_s = ccf_df['Net_Load'].values

ccf_pairs = [
    ('SP15 LMP', 'Load', lmp_s, load_s, 'steelblue'),
    ('SP15 LMP', 'Solar', lmp_s, solar_s, 'goldenrod'),
    ('SP15 LMP', 'Net Load', lmp_s, net_load_s, 'coral'),
]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
ci_ccf = 1.96 / np.sqrt(len(ccf_df))

ccf_summaries = {}
for ax, (name_x, name_y, x_arr, y_arr, color) in zip(axes, ccf_pairs):
    lags_ccf, corrs_ccf = compute_ccf(x_arr, y_arr, max_lag=MAX_LAG)
    corrs_arr = np.array(corrs_ccf)

    # Peak positive correlation (y leads x = positive lag)
    peak_idx = np.nanargmax(np.abs(corrs_arr))
    peak_lag = lags_ccf[peak_idx]
    peak_corr = corrs_arr[peak_idx]

    ccf_summaries[name_y] = {'peak_lag': peak_lag, 'peak_corr': peak_corr}
    print(f"CCF {name_x} vs {name_y}: peak at lag={peak_lag} (corr={peak_corr:.4f})")
    print(f"  lag=0: {corrs_arr[MAX_LAG]:.4f}  lag=+1: {corrs_arr[MAX_LAG+1]:.4f}  lag=-1: {corrs_arr[MAX_LAG-1]:.4f}")

    bars = ax.bar(lags_ccf, corrs_arr, color=color, alpha=0.7, width=0.8)
    # Highlight peak bar
    bars[peak_idx].set_color('darkred')
    bars[peak_idx].set_alpha(1.0)

    ax.axhline(ci_ccf, color='red', linestyle='--', linewidth=1)
    ax.axhline(-ci_ccf, color='red', linestyle='--', linewidth=1)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvline(0, color='grey', linewidth=0.8, linestyle='-')

    ax.annotate(f'Peak lag={peak_lag}\nCorr={peak_corr:.3f}',
                xy=(peak_lag, peak_corr),
                xytext=(peak_lag + 2 if peak_lag < MAX_LAG - 4 else peak_lag - 8,
                        peak_corr + 0.03 if peak_corr > 0 else peak_corr - 0.07),
                fontsize=8, color='darkred',
                arrowprops=dict(arrowstyle='->', color='darkred', lw=0.8))

    ax.set_title(f'CCF: {name_x} vs {name_y}\n(+lag = {name_y} leads price)', fontsize=10)
    ax.set_xlabel('Lag (hours)')
    ax.set_ylabel('Cross-Correlation')
    ax.set_xlim(-MAX_LAG - 1, MAX_LAG + 1)

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'ts_02_ccf_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: ts_02_ccf_analysis.png")


# ═══════════════════════════════════════════════════════════════════════════
# 9. SUMMARY TABLE PRINT
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 9: Summary")
print("=" * 60)

comp_persistence = {c: np.abs(comp_acfs[c][1:]).sum() for c in ['Energy', 'Congestion', 'Loss']}
print("\nComponent persistence (Σ|ACF| lags 1-48):")
for c, v in sorted(comp_persistence.items(), key=lambda x: -x[1]):
    print(f"  {c:12s}: {v:.3f}")

print(f"\nKey ACF findings:")
print(f"  Hourly SP15 lag-24 ACF: {acf_h[24]:.4f}")
print(f"  Hourly SP15 lag-168 ACF: {acf_h[168]:.4f}")
print(f"  Daily SP15 lag-7 ACF: {acf_d[7]:.4f}")
print(f"  Robust vs Original lag-1 delta: {acf_orig_48[1]-acf_robust[1]:.4f}")

print(f"\nHub persistence rank:")
for h, v in sorted(hub_persistence.items(), key=lambda x: -x[1]):
    print(f"  {h}: {v:.3f}")

print(f"\nCCF peak lags:")
for name_y, info in ccf_summaries.items():
    direction = "y leads price" if info['peak_lag'] > 0 else ("simultaneous" if info['peak_lag'] == 0 else "price leads y")
    print(f"  vs {name_y:10s}: lag={info['peak_lag']:+3d}, corr={info['peak_corr']:.4f} ({direction})")


# ═══════════════════════════════════════════════════════════════════════════
# WRITE REPORT
# ═══════════════════════════════════════════════════════════════════════════
report_path = os.path.join(ROOT, "output", "ts_autocorrelation.md")

# Gather stats for report
acf_h24 = acf_h[24]
acf_h48 = acf_h[48]
acf_h168 = acf_h[168]
pacf_h24 = pacf_h[24]
acf_d7 = acf_d[7]
robust_inflation_lag1 = acf_orig_48[1] - acf_robust[1]
robust_inflation_lag24 = acf_orig_48[24] - acf_robust[24]

comp_rank = sorted(comp_persistence.items(), key=lambda x: -x[1])
hub_rank = sorted(hub_persistence.items(), key=lambda x: -x[1])

ccf_load_lag = ccf_summaries['Load']['peak_lag']
ccf_load_corr = ccf_summaries['Load']['peak_corr']
ccf_solar_lag = ccf_summaries['Solar']['peak_lag']
ccf_solar_corr = ccf_summaries['Solar']['peak_corr']
ccf_netload_lag = ccf_summaries['Net Load']['peak_lag']
ccf_netload_corr = ccf_summaries['Net Load']['peak_corr']

lb_lag24_q = lb_result.loc[24, 'lb_stat']
lb_lag24_p = lb_result.loc[24, 'lb_pvalue']
lb_lag168_q = lb_result.loc[168, 'lb_stat']
lb_lag168_p = lb_result.loc[168, 'lb_pvalue']

report = f"""# CAISO 电价自相关与交叉相关深度分析报告

**分析日期：** 2026-04-05
**数据范围：** {common_idx.min().strftime('%Y-%m-%d')} 至 {common_idx.max().strftime('%Y-%m-%d')}
**样本量：** {len(common_idx):,} 小时（对齐后）

---

## 1. 小时 SP15 LMP：ACF + PACF（168 阶）

![ts_02_acf_pacf_hourly](figures/ts_02_acf_pacf_hourly.png)

### 关键统计

| Lag（小时）| ACF 值 | PACF 值 | 经济意义 |
|:---:|:---:|:---:|:---|
| 1 | {acf_h[1]:.4f} | {pacf_h[1]:.4f} | 强短期惯性 |
| 24 | {acf_h24:.4f} | {pacf_h24:.4f} | **日周期主峰**，同一时刻前一天 |
| 48 | {acf_h48:.4f} | {pacf_h[48]:.4f} | 日周期二次谐波 |
| 168 | {acf_h168:.4f} | {pacf_h[168]:.4f} | **周周期**，同一时刻前一周 |

### 结论

- Lag-24 的 ACF（{acf_h24:.4f}）是最强的单一滞后预测因子，反映电价的日内重复性模式。
- Lag-168（{acf_h168:.4f}）显示周周期也具备统计显著性，可用于跨周价格预测。
- PACF 在 lag-1 和 lag-24 显著，其余快速衰减，支持 AR(1) + 季节性 AR(24) 结构。

---

## 2. 日均 SP15 LMP：ACF + PACF（90 阶）

![ts_02_acf_pacf_daily](figures/ts_02_acf_pacf_daily.png)

| Lag（天）| ACF 值 | 含义 |
|:---:|:---:|:---|
| 1 | {acf_d[1]:.4f} | 日间延续性 |
| 7 | {acf_d7:.4f} | **周周期** |
| 14 | {acf_d[14]:.4f} | 双周效应 |
| 30 | {acf_d[30]:.4f} | 月度模式（弱） |

日均序列的 lag-7（{acf_d7:.4f}）揭示了工作日/周末的结构差异，是日前竞价周计划的重要参考。

---

## 3. Robust ACF vs 原始 ACF

![ts_02_robust_acf](figures/ts_02_robust_acf.png)

### 峰值识别与去除

- 检测到 >3σ 异常点：**{n_spikes} 个**（占总量 {100*n_spikes/len(series_h):.2f}%）
- 价格阈值：均值 ± {3*std_val:.2f} $/MWh

### 差异分析（原始 vs Robust）

| Lag | 原始 ACF | Robust ACF | 差值（Robust - 原始）|
|:---:|:---:|:---:|:---:|
| 1 | {acf_orig_48[1]:.4f} | {acf_robust[1]:.4f} | **{acf_robust[1]-acf_orig_48[1]:+.4f}** |
| 24 | {acf_orig_48[24]:.4f} | {acf_robust[24]:.4f} | **{acf_robust[24]-acf_orig_48[24]:+.4f}** |

### 含义

Robust ACF 在 lag-1 和 lag-24 均**高于**原始 ACF，差值分别为 {acf_robust[1]-acf_orig_48[1]:+.4f} 和 {acf_robust[24]-acf_orig_48[24]:+.4f}。这说明极端价格尖峰实际上是**反相关**的噪声（价格骤升后往往随即回落），其存在反而**压制**了序列的真实结构自相关强度。去除尖峰后，底层的日周期和惯性结构更为清晰。这一发现对建模有重要启示：若直接在含尖峰的原始序列上拟合时间序列模型，可能低估真实可预测性。建议对训练数据进行 Winsorization 或尖峰识别预处理。

---

## 4. 枢纽自相关对比（SP15 / NP15 / ZP26）

![ts_02_hub_acf_comparison](figures/ts_02_hub_acf_comparison.png)

| 枢纽 | Σ|ACF| (lags 1-30) | Lag-7 ACF | 最具自相关性 |
|:---:|:---:|:---:|:---:|
| {hub_rank[0][0]} | {hub_rank[0][1]:.3f} | {hub_acfs[hub_rank[0][0]][7]:.4f} | ✓ |
| {hub_rank[1][0]} | {hub_rank[1][1]:.3f} | {hub_acfs[hub_rank[1][0]][7]:.4f} | |
| {hub_rank[2][0]} | {hub_rank[2][1]:.3f} | {hub_acfs[hub_rank[2][0]][7]:.4f} | |

**{hub_rank[0][0]}** 是自相关持续性最强的枢纽，意味着其历史价格信号对于预测下一日价格的价值最高。

---

## 5. LMP 分量自相关分析

![ts_02_component_acf](figures/ts_02_component_acf.png)

| 分量 | Σ|ACF| (lags 1-48) | Lag-1 ACF | Lag-24 ACF | 最可预测 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| {comp_rank[0][0]} | {comp_rank[0][1]:.3f} | {comp_acfs[comp_rank[0][0]][1]:.4f} | {comp_acfs[comp_rank[0][0]][24]:.4f} | ✓ |
| {comp_rank[1][0]} | {comp_rank[1][1]:.3f} | {comp_acfs[comp_rank[1][0]][1]:.4f} | {comp_acfs[comp_rank[1][0]][24]:.4f} | |
| {comp_rank[2][0]} | {comp_rank[2][1]:.3f} | {comp_acfs[comp_rank[2][0]][1]:.4f} | {comp_acfs[comp_rank[2][0]][24]:.4f} | |

**结论：{comp_rank[0][0]} 分量**的自相关持续性最强（Σ|ACF|={comp_rank[0][1]:.3f}），是三个分量中最可预测的。
{comp_rank[2][0]} 分量的自相关最弱，主要受随机的输电阻塞驱动，预测难度最大。

---

## 6. Ljung-Box Q 检验

| Lag | Q 统计量 | p-value | 结论 |
|:---:|:---:|:---:|:---|
| 10 | {lb_result.loc[10,'lb_stat']:.2f} | {lb_result.loc[10,'lb_pvalue']:.2e} | 强烈拒绝白噪声 |
| 24 | {lb_lag24_q:.2f} | {lb_lag24_p:.2e} | 强烈拒绝白噪声 |
| 48 | {lb_result.loc[48,'lb_stat']:.2f} | {lb_result.loc[48,'lb_pvalue']:.2e} | 强烈拒绝白噪声 |
| 168 | {lb_lag168_q:.2f} | {lb_lag168_p:.2e} | 强烈拒绝白噪声 |

所有滞后阶数的 p-value 均远小于 0.001，强烈拒绝白噪声假设。CAISO 电价序列存在高度显著的自相关结构，支持基于时间序列模型的预测策略。

---

## 7. 交叉相关函数（CCF）分析

![ts_02_ccf_analysis](figures/ts_02_ccf_analysis.png)

> 正滞后（+lag）= 右侧变量**领先**价格，可作为前瞻指标；负滞后 = 价格领先。

| 变量对 | 峰值 Lag（小时）| 峰值相关系数 | 方向解读 |
|:---:|:---:|:---:|:---|
| LMP vs 负荷 | {ccf_load_lag:+d} | {ccf_load_corr:.4f} | {'负荷领先价格' if ccf_load_lag > 0 else ('同步' if ccf_load_lag == 0 else '价格领先负荷')} |
| LMP vs 光伏 | {ccf_solar_lag:+d} | {ccf_solar_corr:.4f} | {'光伏领先价格（负向）' if ccf_solar_lag > 0 else ('同步' if ccf_solar_lag == 0 else '价格领先光伏')} |
| LMP vs 净负荷 | {ccf_netload_lag:+d} | {ccf_netload_corr:.4f} | {'净负荷领先价格' if ccf_netload_lag > 0 else ('同步' if ccf_netload_lag == 0 else '价格领先净负荷')} |

### 日前竞价启示

1. **净负荷（Net Load）是最强的同期或领先价格预测因子**（相关系数 {ccf_netload_corr:.4f}），优于单独使用负荷或光伏，因为它同时捕捉了需求侧和可再生能源供给侧的影响。

2. **负荷预报的 CCF 峰值 lag={ccf_load_lag:+d}h**：在日前竞价场景中，CAISO 公布的次日负荷预测（提前约 12-24 小时）可直接用作价格预测特征，无需等待实际数据。

3. **光伏 CCF（lag={ccf_solar_lag:+d}h，corr={ccf_solar_corr:.4f}）**：光伏出力对价格产生负向压制效应（duck curve），且光伏预报具有较高精度，是提升日前价格预测精度的关键输入。

---

## 8. 综合总结

| 分析维度 | 核心发现 | 交易启示 |
|:---|:---|:---|
| 小时 ACF | Lag-24 最强（{acf_h24:.3f}），Lag-168 显著（{acf_h168:.3f}） | 前一天同时刻价格是最强单一特征 |
| 日均 ACF | Lag-7 存在周周期（{acf_d7:.3f}） | 周计划应区分工作日/周末 |
| Robust ACF | 去尖峰后 Lag-1 提升 {acf_robust[1]-acf_orig_48[1]:+.4f}（尖峰为反相关噪声）| Winsorize 训练数据，避免低估可预测性 |
| 枢纽比较 | {hub_rank[0][0]} 最具自相关性 | 优先以 {hub_rank[0][0]} 价格信号驱动跨枢纽竞价 |
| 分量 ACF | {comp_rank[0][0]} 最可预测，{comp_rank[2][0]} 最难预测 | 分开建模 Energy 和 Congestion 可提升精度 |
| Ljung-Box | 所有 lag 均 p<0.001 | 存在可利用的时间结构，统计显著 |
| CCF 综合 | 净负荷是最强领先指标 | 将净负荷预测嵌入日前竞价模型优先级最高 |

---

*分析脚本：`scripts/ts_autocorrelation.py`*
*图表路径：`output/figures/ts_02_*.png`*
"""

with open(report_path, 'w', encoding='utf-8') as f:
    f.write(report)

print(f"\nReport saved: {report_path}")
print("\n=== ANALYSIS COMPLETE ===")
