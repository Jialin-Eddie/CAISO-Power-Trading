"""
EDA Strategy Analysis for CAISO Electricity Market Data
Analyzes trading signal potential across 8 dimensions.
"""

import os
import glob
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.stattools import acf

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE = "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy"
DAM_DIR = os.path.join(BASE, "data/raw/dam_lmp")
RTM_DIR = os.path.join(BASE, "data/raw/rtm_lmp")
FIG_DIR = os.path.join(BASE, "output/figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ── Load helpers ───────────────────────────────────────────────────────────────
def load_parquets(directory):
    files = sorted(glob.glob(os.path.join(directory, "*.parquet")))
    dfs = []
    for f in files:
        df = pd.read_parquet(f)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

print("Loading DAM data...")
dam_raw = load_parquets(DAM_DIR)
print(f"  DAM rows: {len(dam_raw):,}")

print("Loading RTM data...")
rtm_raw = load_parquets(RTM_DIR)
print(f"  RTM rows: {len(rtm_raw):,}")

# ── Pivot to wide format ───────────────────────────────────────────────────────
def pivot_lmp(df, time_col='Interval Start'):
    loc_map = {
        'TH_SP15_GEN-APND': 'SP15',
        'TH_NP15_GEN-APND': 'NP15',
        'TH_ZP26_GEN-APND': 'ZP26',
    }
    df = df.copy()
    df['loc'] = df['Location'].map(loc_map)
    df[time_col] = pd.to_datetime(df[time_col], utc=False).dt.tz_localize(None)
    pivot = df.pivot_table(index=time_col, columns='loc', values='LMP', aggfunc='mean')
    pivot.index.name = 'ts'
    return pivot

print("Pivoting DAM...")
dam = pivot_lmp(dam_raw)
print(f"  DAM shape: {dam.shape}, range: {dam.index.min()} – {dam.index.max()}")

print("Pivoting RTM...")
rtm = pivot_lmp(rtm_raw)
print(f"  RTM shape: {rtm.shape}, range: {rtm.index.min()} – {rtm.index.max()}")

# ── Helper: save figure ────────────────────────────────────────────────────────
def savefig(name):
    path = os.path.join(FIG_DIR, f"strat_{name}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")

# ─────────────────────────────────────────────────────────────────────────────
# 1. PEAK / OFF-PEAK SPREAD  (SP15, weekday peak = HE07-22)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1] Peak-Offpeak spread...")

sp15_dam = dam[['SP15']].copy()
sp15_dam['date'] = sp15_dam.index.date
sp15_dam['hour'] = sp15_dam.index.hour
sp15_dam['weekday'] = sp15_dam.index.dayofweek  # 0=Mon, 6=Sun

# peak = weekday HE07-22 (hour 6 to 21 in 0-based)
sp15_dam['is_peak'] = (sp15_dam['weekday'] < 5) & (sp15_dam['hour'].between(6, 21))

daily_peak = sp15_dam.groupby(['date', 'is_peak'])['SP15'].mean().unstack('is_peak')
daily_peak.columns = ['offpeak', 'peak']
daily_spread = (daily_peak['peak'] - daily_peak['offpeak']).dropna()
daily_spread.index = pd.to_datetime(daily_spread.index)

print(f"  Peak-Offpeak spread stats:\n{daily_spread.describe().round(2)}")
print(f"  % days with positive spread: {(daily_spread > 0).mean()*100:.1f}%")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(daily_spread.index, daily_spread.values, alpha=0.7, linewidth=0.8, color='steelblue')
axes[0].axhline(daily_spread.mean(), color='red', linestyle='--', linewidth=1.5, label=f'Mean=${daily_spread.mean():.2f}')
axes[0].set_title('SP15 Daily Peak-Offpeak Spread')
axes[0].set_ylabel('$/MWh')
axes[0].legend()
axes[0].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
axes[0].tick_params(axis='x', rotation=30)

axes[1].hist(daily_spread.values, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
axes[1].axvline(daily_spread.mean(), color='red', linestyle='--', linewidth=1.5, label=f'Mean={daily_spread.mean():.2f}')
axes[1].axvline(0, color='black', linestyle='-', linewidth=1)
axes[1].set_title('Distribution of Peak-Offpeak Spread')
axes[1].set_xlabel('$/MWh')
axes[1].legend()
savefig('01_peak_offpeak_spread')

# ─────────────────────────────────────────────────────────────────────────────
# 2. SP15-NP15 BASIS SPREAD
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2] SP15-NP15 basis spread...")

dam['basis'] = dam['SP15'] - dam['NP15']
daily_basis = dam['basis'].resample('D').mean().dropna()

roll30_basis = daily_basis.rolling(30).mean()

print(f"  Basis spread stats:\n{daily_basis.describe().round(2)}")
print(f"  % days SP15 > NP15: {(daily_basis > 0).mean()*100:.1f}%")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(daily_basis.index, daily_basis.values, alpha=0.6, linewidth=0.8, color='darkorange', label='Daily Basis')
axes[0].plot(roll30_basis.index, roll30_basis.values, color='darkred', linewidth=2, label='30d Rolling Mean')
axes[0].axhline(0, color='black', linewidth=1, linestyle='--')
axes[0].set_title('SP15-NP15 Daily Basis')
axes[0].set_ylabel('$/MWh')
axes[0].legend()
axes[0].tick_params(axis='x', rotation=30)

axes[1].hist(daily_basis.values, bins=50, color='darkorange', edgecolor='white', alpha=0.8)
axes[1].axvline(0, color='black', linewidth=1)
axes[1].axvline(daily_basis.mean(), color='red', linestyle='--', linewidth=1.5, label=f'Mean={daily_basis.mean():.2f}')
axes[1].set_title('Distribution of SP15-NP15 Basis')
axes[1].set_xlabel('$/MWh')
axes[1].legend()

axes[2].plot(roll30_basis.index, roll30_basis.values, color='darkred', linewidth=1.5)
axes[2].axhline(0, color='black', linewidth=1, linestyle='--')
axes[2].fill_between(roll30_basis.index, 0, roll30_basis.values,
                      where=roll30_basis.values > 0, alpha=0.3, color='green', label='SP15 Premium')
axes[2].fill_between(roll30_basis.index, 0, roll30_basis.values,
                      where=roll30_basis.values < 0, alpha=0.3, color='red', label='NP15 Premium')
axes[2].set_title('30-Day Rolling Basis Mean')
axes[2].set_ylabel('$/MWh')
axes[2].legend()
axes[2].tick_params(axis='x', rotation=30)
savefig('02_sp15_np15_basis')

# ─────────────────────────────────────────────────────────────────────────────
# 3. AUTOCORRELATION of daily SP15 LMP
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3] Autocorrelation analysis...")

daily_sp15 = dam['SP15'].resample('D').mean().dropna()
acf_values, confint = acf(daily_sp15.values, nlags=30, alpha=0.05)
lags = np.arange(len(acf_values))
ci_width = (confint[:, 1] - confint[:, 0]) / 2

print(f"  ACF lag1={acf_values[1]:.3f}, lag7={acf_values[7]:.3f}, lag14={acf_values[14]:.3f}, lag30={acf_values[30]:.3f}")
sig_lags = [i for i in range(1, 31) if abs(acf_values[i]) > ci_width[i]]
print(f"  Significant lags: {sig_lags}")

fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(lags[1:], acf_values[1:], color=['red' if abs(v) > w else 'steelblue'
                                          for v, w in zip(acf_values[1:], ci_width[1:])],
       alpha=0.8, width=0.6)
ax.axhline(0, color='black', linewidth=0.8)
ax.fill_between(lags, ci_width, -ci_width, alpha=0.15, color='gray', label='95% CI')
ax.set_xlabel('Lag (days)')
ax.set_ylabel('Autocorrelation')
ax.set_title('ACF of Daily Average SP15 LMP (lags 1-30)')
ax.set_xticks(lags[1:])
ax.legend()
savefig('03_acf_sp15')

# ─────────────────────────────────────────────────────────────────────────────
# 4. DAM-RTM SPREAD (Virtual Bidding)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4] DAM-RTM virtual bidding spread...")

# RTM is 5-min; aggregate to hourly
rtm_hourly = rtm.resample('h').mean()

# Find overlapping period
overlap_start = max(dam.index.min(), rtm_hourly.index.min())
overlap_end = min(dam.index.max(), rtm_hourly.index.max())
print(f"  Overlap: {overlap_start} – {overlap_end}")

dam_ov = dam.loc[overlap_start:overlap_end, 'SP15']
rtm_ov = rtm_hourly.loc[overlap_start:overlap_end, 'SP15']

spread_df = pd.DataFrame({'DAM': dam_ov, 'RTM': rtm_ov}).dropna()
spread_df['spread'] = spread_df['DAM'] - spread_df['RTM']

print(f"  DAM-RTM spread stats:\n{spread_df['spread'].describe().round(2)}")
print(f"  % hours DAM > RTM: {(spread_df['spread'] > 0).mean()*100:.1f}%")

spread_df['hour'] = spread_df.index.hour
by_hour = spread_df.groupby('hour')['spread'].mean()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(spread_df['spread'].clip(-100, 100).values, bins=80,
             color='purple', edgecolor='white', alpha=0.8)
axes[0].axvline(0, color='black', linewidth=1)
axes[0].axvline(spread_df['spread'].mean(), color='red', linestyle='--',
                linewidth=1.5, label=f'Mean={spread_df["spread"].mean():.2f}')
axes[0].set_title('DAM-RTM Spread Distribution (SP15, clipped ±$100)')
axes[0].set_xlabel('$/MWh')
axes[0].legend()

colors = ['crimson' if v > 0 else 'steelblue' for v in by_hour.values]
axes[1].bar(by_hour.index, by_hour.values, color=colors, alpha=0.85)
axes[1].axhline(0, color='black', linewidth=1)
axes[1].set_title('Average DAM-RTM Spread by Hour of Day')
axes[1].set_xlabel('Hour of Day')
axes[1].set_ylabel('$/MWh')
axes[1].set_xticks(range(0, 24))
savefig('04_dam_rtm_spread')

# ─────────────────────────────────────────────────────────────────────────────
# 5. INTRADAY VOLATILITY PATTERN (RTM 5-min std by hour)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5] Intraday volatility pattern...")

rtm_sp15 = rtm[['SP15']].copy()
rtm_sp15['hour'] = rtm_sp15.index.hour

# Std of 5-min values within each hour group across all days
hourly_vol = rtm_sp15.groupby('hour')['SP15'].std()
print(f"  Most volatile hour: HE{hourly_vol.idxmax()+1} (std=${hourly_vol.max():.2f})")
print(f"  Least volatile hour: HE{hourly_vol.idxmin()+1} (std=${hourly_vol.min():.2f})")

fig, ax = plt.subplots(figsize=(12, 6))
colors = ['crimson' if v == hourly_vol.max() else 'steelblue' for v in hourly_vol.values]
ax.bar(hourly_vol.index, hourly_vol.values, color=colors, alpha=0.85)
ax.set_title('RTM Intraday Volatility by Hour (Std of 5-min SP15 LMP)')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Std Dev ($/MWh)')
ax.set_xticks(range(0, 24))
savefig('05_intraday_volatility')

# ─────────────────────────────────────────────────────────────────────────────
# 6. WEEKLY SEASONALITY
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6] Weekly seasonality...")

daily_sp15_df = daily_sp15.to_frame('SP15')
daily_sp15_df['dow'] = pd.to_datetime(daily_sp15_df.index).dayofweek
dow_avg = daily_sp15_df.groupby('dow')['SP15'].mean()
dow_std = daily_sp15_df.groupby('dow')['SP15'].std()
dow_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

print(f"  Day-of-week averages:\n{pd.Series(dow_avg.values, index=dow_names).round(2)}")

fig, ax = plt.subplots(figsize=(10, 6))
colors = ['steelblue' if d < 5 else 'sandybrown' for d in range(7)]
ax.bar(dow_names, dow_avg.values, yerr=dow_std.values / np.sqrt(len(daily_sp15_df) / 7),
       color=colors, alpha=0.85, capsize=5, ecolor='gray')
ax.set_title('Average Daily SP15 LMP by Day of Week')
ax.set_ylabel('$/MWh')
ax.set_xlabel('Day of Week')
ax.axhline(dow_avg.mean(), color='red', linestyle='--', linewidth=1.5,
           label=f'Overall Mean=${dow_avg.mean():.2f}')
ax.legend()
savefig('06_weekly_seasonality')

# ─────────────────────────────────────────────────────────────────────────────
# 7. PRICE REGIME DETECTION
# ─────────────────────────────────────────────────────────────────────────────
print("\n[7] Price regime detection...")

def classify_regime(price):
    if price < 20:
        return 'Low (<$20)'
    elif price < 60:
        return 'Normal ($20-60)'
    elif price < 100:
        return 'High ($60-100)'
    else:
        return 'Spike (>$100)'

daily_sp15_df['regime'] = daily_sp15_df['SP15'].apply(classify_regime)
daily_sp15_df['month'] = pd.to_datetime(daily_sp15_df.index).to_period('M')

regime_monthly = daily_sp15_df.groupby(['month', 'regime']).size().unstack(fill_value=0)
regime_order = ['Low (<$20)', 'Normal ($20-60)', 'High ($60-100)', 'Spike (>$100)']
for r in regime_order:
    if r not in regime_monthly.columns:
        regime_monthly[r] = 0
regime_monthly = regime_monthly[regime_order]

print(f"  Overall regime distribution:\n{daily_sp15_df['regime'].value_counts().to_string()}")

fig, ax = plt.subplots(figsize=(14, 6))
colors_regime = ['#2196F3', '#4CAF50', '#FF9800', '#F44336']
regime_monthly.plot(kind='bar', stacked=True, ax=ax,
                    color=colors_regime, alpha=0.85, width=0.85)
ax.set_title('Monthly Price Regime Frequency (SP15 DAM)')
ax.set_xlabel('Month')
ax.set_ylabel('Days')
ax.legend(loc='upper right', fontsize=9)
ax.tick_params(axis='x', rotation=45)
savefig('07_price_regimes')

# ─────────────────────────────────────────────────────────────────────────────
# 8. SIMPLE MEAN REVERSION BACKTEST
# ─────────────────────────────────────────────────────────────────────────────
print("\n[8] Mean reversion backtest...")

bt = daily_sp15_df[['SP15']].copy()
bt.index = pd.to_datetime(bt.index)
bt['roll30'] = bt['SP15'].rolling(30).mean()
bt = bt.dropna()

# Signal: 1=long (price < 0.5x mean), -1=short (price > 2x mean), else 0
bt['signal'] = 0
bt.loc[bt['SP15'] > 2 * bt['roll30'], 'signal'] = -1
bt.loc[bt['SP15'] < 0.5 * bt['roll30'], 'signal'] = 1

# PnL: enter on signal day close, exit next day close
bt['position'] = bt['signal'].shift(1).fillna(0)  # trade next day
bt['price_return'] = bt['SP15'].diff()
bt['pnl'] = bt['position'] * bt['price_return']
bt['cum_pnl'] = bt['pnl'].cumsum()

total_pnl = bt['pnl'].sum()
n_trades = (bt['position'] != bt['position'].shift()).sum()
win_rate = (bt.loc[bt['position'] != 0, 'pnl'] > 0).mean()
sharpe = bt['pnl'].mean() / bt['pnl'].std() * np.sqrt(252)

print(f"  Total PnL: ${total_pnl:.2f}/MWh cumulative")
print(f"  Number of position changes: {n_trades}")
print(f"  Win rate (days with non-zero position): {win_rate*100:.1f}%")
print(f"  Annualized Sharpe: {sharpe:.2f}")
print(f"  Long days: {(bt['position']==1).sum()}, Short days: {(bt['position']==-1).sum()}")

signal_counts = bt['signal'].value_counts()
print(f"  Signal distribution:\n{signal_counts.to_string()}")

fig, axes = plt.subplots(2, 1, figsize=(14, 10))

axes[0].plot(bt.index, bt['SP15'], alpha=0.7, linewidth=0.8, color='steelblue', label='SP15 Price')
axes[0].plot(bt.index, bt['roll30'], color='orange', linewidth=1.5, label='30d Rolling Mean')
axes[0].plot(bt.index, 2 * bt['roll30'], color='red', linestyle='--', linewidth=1, label='2x Mean (Short)')
axes[0].plot(bt.index, 0.5 * bt['roll30'], color='green', linestyle='--', linewidth=1, label='0.5x Mean (Long)')
axes[0].set_title('Mean Reversion Backtest Signals')
axes[0].set_ylabel('$/MWh')
axes[0].legend(fontsize=9)

axes[1].plot(bt.index, bt['cum_pnl'], color='darkgreen', linewidth=1.5)
axes[1].fill_between(bt.index, 0, bt['cum_pnl'],
                      where=bt['cum_pnl'] > 0, alpha=0.2, color='green')
axes[1].fill_between(bt.index, 0, bt['cum_pnl'],
                      where=bt['cum_pnl'] < 0, alpha=0.2, color='red')
axes[1].axhline(0, color='black', linewidth=1)
axes[1].set_title(f'Cumulative PnL (Annualized Sharpe={sharpe:.2f})')
axes[1].set_ylabel('Cumulative $/MWh')
axes[1].set_xlabel('Date')
savefig('08_mean_reversion_backtest')

# ─────────────────────────────────────────────────────────────────────────────
# Summary stats for report
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== SUMMARY STATISTICS FOR REPORT ===")
print(f"Data range (DAM): {dam.index.min().date()} – {dam.index.max().date()}")
print(f"Data range (RTM): {rtm.index.min().date()} – {rtm.index.max().date()}")
print(f"Peak-offpeak mean spread: ${daily_spread.mean():.2f}/MWh")
print(f"SP15-NP15 mean basis: ${daily_basis.mean():.2f}/MWh")
print(f"ACF lag1: {acf_values[1]:.3f}")
print(f"DAM-RTM mean spread: ${spread_df['spread'].mean():.2f}/MWh")
print(f"Max intraday vol hour: {hourly_vol.idxmax()} (std=${hourly_vol.max():.2f})")
print(f"Weekend avg: ${dow_avg.iloc[5:].mean():.2f} vs Weekday avg: ${dow_avg.iloc[:5].mean():.2f}")
print(f"Backtest Sharpe: {sharpe:.2f}")

print("\nAll figures saved to:", FIG_DIR)
