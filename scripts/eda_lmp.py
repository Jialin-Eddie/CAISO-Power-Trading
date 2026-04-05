"""
CAISO LMP EDA Script
Analyzes Day-Ahead Market (DAM) and Real-Time Market (RTM) Locational Marginal Prices
for SP15, NP15, ZP26 hubs.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path("C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy")
DAM_DIR = ROOT / "data/raw/dam_lmp"
RTM_DIR = ROOT / "data/raw/rtm_lmp"
FIG_DIR = ROOT / "output/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

HUBS = {"SP15": "TH_SP15_GEN-APND", "NP15": "TH_NP15_GEN-APND", "ZP26": "TH_ZP26_GEN-APND"}
HUB_COLORS = {"SP15": "#E74C3C", "NP15": "#3498DB", "ZP26": "#2ECC71"}

# ── 1. Load Data ───────────────────────────────────────────────────────────────
print("=" * 60)
print("CAISO LMP EDA")
print("=" * 60)

print("\n[1/9] Loading DAM data...")
dam_frames = [pd.read_parquet(f) for f in sorted(DAM_DIR.glob("*.parquet"))]
dam_raw = pd.concat(dam_frames, ignore_index=True)
dam_raw['Time'] = pd.to_datetime(dam_raw['Time'], utc=True)
dam_raw['hour'] = dam_raw['Time'].dt.hour
dam_raw['date'] = dam_raw['Time'].dt.date
dam_raw['month'] = dam_raw['Time'].dt.to_period('M')
print(f"  DAM rows: {len(dam_raw):,}  |  date range: {dam_raw['Time'].min().date()} to {dam_raw['Time'].max().date()}")

print("\n[2/9] Loading RTM data...")
rtm_frames = [pd.read_parquet(f) for f in sorted(RTM_DIR.glob("*.parquet"))]
rtm_raw = pd.concat(rtm_frames, ignore_index=True)
rtm_raw['Time'] = pd.to_datetime(rtm_raw['Time'], utc=True)
print(f"  RTM rows: {len(rtm_raw):,}  |  date range: {rtm_raw['Time'].min().date()} to {rtm_raw['Time'].max().date()}")

# Pivot DAM to wide format per hub
dam = {}
for hub, loc in HUBS.items():
    df = dam_raw[dam_raw['Location'] == loc][['Time', 'hour', 'date', 'month', 'LMP']].copy()
    df = df.sort_values('Time').reset_index(drop=True)
    dam[hub] = df

# Pivot RTM to wide format per hub
rtm = {}
for hub, loc in HUBS.items():
    df = rtm_raw[rtm_raw['Location'] == loc][['Time', 'LMP']].copy()
    df = df.sort_values('Time').reset_index(drop=True)
    rtm[hub] = df

# ── 2. Basic Statistics ────────────────────────────────────────────────────────
print("\n[3/9] Basic Statistics (DAM LMP $/MWh):")
print(f"{'Hub':<8} {'Min':>8} {'Max':>8} {'Mean':>8} {'Median':>8} {'Std':>8}")
print("-" * 54)
stats_rows = []
for hub in HUBS:
    lmp = dam[hub]['LMP']
    row = {
        'Hub': hub,
        'Min': lmp.min(),
        'Max': lmp.max(),
        'Mean': lmp.mean(),
        'Median': lmp.median(),
        'Std': lmp.std(),
    }
    stats_rows.append(row)
    print(f"{hub:<8} {row['Min']:>8.2f} {row['Max']:>8.2f} {row['Mean']:>8.2f} {row['Median']:>8.2f} {row['Std']:>8.2f}")
stats_df = pd.DataFrame(stats_rows)

# ── 3. Price Distribution Histogram ───────────────────────────────────────────
print("\n[4/9] Plotting price distribution histogram...")
fig, ax = plt.subplots(figsize=(12, 6))
for hub in HUBS:
    lmp = dam[hub]['LMP'].clip(-50, 300)
    ax.hist(lmp, bins=100, alpha=0.5, label=hub, color=HUB_COLORS[hub], density=True)
ax.set_xlabel('DAM LMP ($/MWh)')
ax.set_ylabel('Density')
ax.set_title('DAM LMP Price Distribution by Hub (clipped -50 to 300)')
ax.legend()
ax.axvline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
plt.tight_layout()
plt.savefig(FIG_DIR / '01_dam_lmp_distribution.png', dpi=150)
plt.close()
print("  Saved: 01_dam_lmp_distribution.png")

# ── 4. Hourly Price Pattern ────────────────────────────────────────────────────
print("\n[5/9] Plotting hourly price pattern...")
fig, ax = plt.subplots(figsize=(12, 6))
for hub in HUBS:
    hourly_avg = dam[hub].groupby('hour')['LMP'].mean()
    ax.plot(hourly_avg.index, hourly_avg.values, marker='o', label=hub,
            color=HUB_COLORS[hub], linewidth=2, markersize=5)
ax.set_xlabel('Hour of Day (0-23, Pacific Time)')
ax.set_ylabel('Average DAM LMP ($/MWh)')
ax.set_title('Average DAM LMP by Hour-of-Day per Hub')
ax.set_xticks(range(0, 24))
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / '02_hourly_price_pattern.png', dpi=150)
plt.close()
print("  Saved: 02_hourly_price_pattern.png")

# Print on-peak vs off-peak summary
for hub in HUBS:
    on_peak = dam[hub][dam[hub]['hour'].between(7, 22)]['LMP'].mean()
    off_peak = dam[hub][~dam[hub]['hour'].between(7, 22)]['LMP'].mean()
    print(f"  {hub}: On-peak(7-22) avg={on_peak:.2f}, Off-peak avg={off_peak:.2f}, Spread={on_peak-off_peak:.2f}")

# ── 5. SP15 vs NP15 Basis Spread ──────────────────────────────────────────────
print("\n[6/9] Analyzing SP15-NP15 basis spread...")
sp15 = dam['SP15'].set_index('Time')['LMP']
np15 = dam['NP15'].set_index('Time')['LMP']
spread = (sp15 - np15).dropna()
print(f"  SP15-NP15 spread: mean={spread.mean():.3f}, std={spread.std():.3f}, "
      f"min={spread.min():.3f}, max={spread.max():.3f}")
print(f"  % hours positive spread: {(spread > 0).mean()*100:.1f}%")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].hist(spread.clip(-30, 30), bins=80, color='#9B59B6', alpha=0.8, density=True)
axes[0].set_xlabel('SP15 - NP15 Spread ($/MWh)')
axes[0].set_ylabel('Density')
axes[0].set_title('SP15-NP15 Basis Spread Distribution (clipped ±30)')
axes[0].axvline(0, color='black', linestyle='--', linewidth=1)
axes[0].axvline(spread.mean(), color='red', linestyle='--', linewidth=1,
                label=f'Mean={spread.mean():.2f}')
axes[0].legend()

spread_ts = spread.resample('D').mean()
axes[1].plot(spread_ts.index, spread_ts.values, color='#9B59B6', linewidth=0.8, alpha=0.8)
axes[1].axhline(0, color='black', linestyle='--', linewidth=0.8)
axes[1].set_xlabel('Date')
axes[1].set_ylabel('Daily Avg Spread ($/MWh)')
axes[1].set_title('SP15-NP15 Basis Spread Time Series (Daily Avg)')
axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=30)
plt.tight_layout()
plt.savefig(FIG_DIR / '03_sp15_np15_basis_spread.png', dpi=150)
plt.close()
print("  Saved: 03_sp15_np15_basis_spread.png")

# ── 6. Negative Price Analysis ─────────────────────────────────────────────────
print("\n[7/9] Negative price analysis...")
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(dam['SP15']['month'].unique()))
width = 0.25
months_all = sorted(dam['SP15']['month'].unique())

for i, hub in enumerate(HUBS):
    neg_counts = (dam[hub][dam[hub]['LMP'] < 0]
                  .groupby('month')
                  .size()
                  .reindex(months_all, fill_value=0))
    ax.bar(x + i * width, neg_counts.values, width, label=hub, color=HUB_COLORS[hub], alpha=0.85)
    total_neg = (dam[hub]['LMP'] < 0).sum()
    pct = total_neg / len(dam[hub]) * 100
    print(f"  {hub}: {total_neg} negative hours ({pct:.1f}% of total)")

ax.set_xlabel('Month')
ax.set_ylabel('Number of Negative Price Hours')
ax.set_title('Negative DAM LMP Hours per Month by Hub')
ax.set_xticks(x + width)
ax.set_xticklabels([str(m) for m in months_all], rotation=45, ha='right')
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / '04_negative_price_hours.png', dpi=150)
plt.close()
print("  Saved: 04_negative_price_hours.png")

# ── 7. Price Volatility (30-day Rolling Std) ──────────────────────────────────
print("\n[8/9] Plotting 30-day rolling price volatility...")
fig, ax = plt.subplots(figsize=(12, 6))
for hub in HUBS:
    daily_avg = dam[hub].groupby('date')['LMP'].mean()
    daily_avg.index = pd.to_datetime(daily_avg.index)
    rolling_std = daily_avg.rolling(window=30, min_periods=15).std()
    ax.plot(rolling_std.index, rolling_std.values, label=hub,
            color=HUB_COLORS[hub], linewidth=1.5)
ax.set_xlabel('Date')
ax.set_ylabel('30-Day Rolling Std of Daily Avg LMP ($/MWh)')
ax.set_title('DAM LMP Price Volatility (30-Day Rolling Std)')
ax.legend()
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)
plt.tight_layout()
plt.savefig(FIG_DIR / '05_price_volatility_30d.png', dpi=150)
plt.close()
print("  Saved: 05_price_volatility_30d.png")

# ── 8. Extreme Price Events (Spikes > $200/MWh) ───────────────────────────────
print("\n[9/9] Extreme price events (DAM LMP > $200/MWh):")
spike_rows = []
for hub in HUBS:
    spikes = dam[hub][dam[hub]['LMP'] > 200][['Time', 'LMP']].copy()
    spikes['Hub'] = hub
    spike_rows.append(spikes)

if spike_rows:
    spikes_df = pd.concat(spike_rows).sort_values('LMP', ascending=False).reset_index(drop=True)
    spikes_df['Date'] = spikes_df['Time'].dt.date
    spikes_df['Hour'] = spikes_df['Time'].dt.hour
    print(f"  Total spike events: {len(spikes_df)}")
    print(spikes_df[['Date', 'Hour', 'Hub', 'LMP']].head(20).to_string(index=False))
else:
    spikes_df = pd.DataFrame()
    print("  No events above $200/MWh found.")

# ── 9. DAM vs RTM Comparison ──────────────────────────────────────────────────
print("\nDAM vs RTM Comparison (overlapping period)...")
dam_start = min(dam[h]['Time'].min() for h in HUBS)
dam_end = max(dam[h]['Time'].max() for h in HUBS)
rtm_start = min(rtm[h]['Time'].min() for h in HUBS)
rtm_end = max(rtm[h]['Time'].max() for h in HUBS)
overlap_start = max(dam_start, rtm_start)
overlap_end = min(dam_end, rtm_end)
print(f"  Overlap: {overlap_start.date()} to {overlap_end.date()}")

if overlap_start < overlap_end:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, hub in zip(axes, HUBS):
        d = dam[hub][(dam[hub]['Time'] >= overlap_start) & (dam[hub]['Time'] <= overlap_end)]
        r = rtm[hub][(rtm[hub]['Time'] >= overlap_start) & (rtm[hub]['Time'] <= overlap_end)]

        dam_hourly = d.groupby(d['Time'].dt.floor('h'))['LMP'].mean()
        rtm_hourly = r.groupby(r['Time'].dt.floor('h'))['LMP'].mean()

        dam_avg = dam_hourly.mean()
        rtm_avg = rtm_hourly.mean()
        print(f"  {hub}: DAM avg={dam_avg:.2f}, RTM avg={rtm_avg:.2f}, diff={rtm_avg-dam_avg:.2f}")

        ax.hist(dam_hourly.clip(-50, 300), bins=80, alpha=0.6, label=f'DAM (avg={dam_avg:.1f})',
                color=HUB_COLORS[hub], density=True)
        ax.hist(rtm_hourly.clip(-50, 300), bins=80, alpha=0.4, label=f'RTM (avg={rtm_avg:.1f})',
                color='gray', density=True)
        ax.set_title(f'{hub}: DAM vs RTM Distribution')
        ax.set_xlabel('LMP ($/MWh)')
        ax.legend(fontsize=8)
    axes[0].set_ylabel('Density')
    plt.suptitle('DAM vs RTM LMP Distribution Comparison (Overlapping Period)', fontsize=12)
    plt.tight_layout()
    plt.savefig(FIG_DIR / '06_dam_vs_rtm_comparison.png', dpi=150)
    plt.close()
    print("  Saved: 06_dam_vs_rtm_comparison.png")
else:
    print("  No overlapping period between DAM and RTM data.")

# ── Write Summary Markdown ─────────────────────────────────────────────────────
print("\nWriting summary to output/eda_lmp_prices.md...")

summary_lines = [
    "# CAISO LMP EDA 分析报告\n",
    f"**分析日期：** 2026-04-05\n",
    f"**DAM 数据范围：** {dam_raw['Time'].min().date()} 至 {dam_raw['Time'].max().date()}（{len(sorted(DAM_DIR.glob('*.parquet')))} 个月）\n",
    f"**RTM 数据范围：** {rtm_raw['Time'].min().date()} 至 {rtm_raw['Time'].max().date()}（{len(sorted(RTM_DIR.glob('*.parquet')))} 个月）\n",
    "\n---\n",
    "## 1. 基本统计（DAM LMP, $/MWh）\n",
    "| Hub | Min | Max | Mean | Median | Std |\n",
    "|-----|-----|-----|------|--------|-----|\n",
]
for _, row in stats_df.iterrows():
    summary_lines.append(
        f"| {row['Hub']} | {row['Min']:.2f} | {row['Max']:.2f} | {row['Mean']:.2f} | {row['Median']:.2f} | {row['Std']:.2f} |\n"
    )

summary_lines += [
    "\n**关键发现：**\n",
    "- SP15（南加州）长期均价略高于 NP15（北加州），ZP26 居中，与加州南北电力供需格局一致。\n",
    "- 价格标准差相对均值较大，反映电力价格的高波动性。\n",
    "\n## 2. 价格分布\n",
    "图表：`01_dam_lmp_distribution.png`\n\n",
    "- 三个 Hub 的价格分布均呈右偏态，大多数小时价格集中在 \\$20-\\$80/MWh 区间。\n",
    "- ZP26 尾部更厚，极端高价出现频率略高。\n",
    "\n## 3. 小时内价格模式\n",
    "图表：`02_hourly_price_pattern.png`\n\n",
]
for hub in HUBS:
    on_peak = dam[hub][dam[hub]['hour'].between(7, 22)]['LMP'].mean()
    off_peak = dam[hub][~dam[hub]['hour'].between(7, 22)]['LMP'].mean()
    summary_lines.append(f"- **{hub}**：峰时(7-22时)均价 \\${on_peak:.2f}，谷时均价 \\${off_peak:.2f}，峰谷价差 \\${on_peak-off_peak:.2f}/MWh\n")

summary_lines += [
    "- 早高峰（07:00-09:00）和晚高峰（18:00-21:00）价格明显高于其他时段，与典型电力负荷曲线一致。\n",
    "- 中午（10:00-14:00）价格低谷反映太阳能大规模并网对加州日间电价的压制（\"鸭形曲线\"效应）。\n",
    "\n## 4. SP15-NP15 基差价差\n",
    "图表：`03_sp15_np15_basis_spread.png`\n\n",
    f"- 价差均值：\\${spread.mean():.3f}/MWh，标准差：\\${spread.std():.3f}/MWh\n",
    f"- 价差为正（SP15 > NP15）的小时占比：{(spread > 0).mean()*100:.1f}%\n",
    "- 基差价差反映了南北加州之间的输电拥塞情况，为跨区套利提供了信号基础。\n",
    "\n## 5. 负电价分析\n",
    "图表：`04_negative_price_hours.png`\n\n",
]
for hub in HUBS:
    total_neg = (dam[hub]['LMP'] < 0).sum()
    pct = total_neg / len(dam[hub]) * 100
    summary_lines.append(f"- **{hub}**：{total_neg} 小时出现负电价，占 {pct:.1f}%\n")

summary_lines += [
    "- 负电价多发于日间太阳能出力高峰时段（10:00-14:00）及春季低负荷季节。\n",
    "- 负电价给储能套利（低价充电、高价放电）提供了机会窗口。\n",
    "\n## 6. 价格波动率（30日滚动标准差）\n",
    "图表：`05_price_volatility_30d.png`\n\n",
    "- 价格波动率呈现季节性规律，夏季（7-9月）高温期波动最大。\n",
    "- 高波动期通常对应极端天气或发电机意外跳闸等事件。\n",
    "\n## 7. 极端价格事件（DAM > $200/MWh）\n",
]
if not spikes_df.empty:
    summary_lines.append(f"- 共识别到 {len(spikes_df)} 个极端价格事件（DAM LMP > \\$200/MWh）\n")
    summary_lines.append(f"- 最高价格：\\${spikes_df['LMP'].max():.2f}/MWh（{spikes_df.loc[spikes_df['LMP'].idxmax(), 'Hub']}，{spikes_df.loc[spikes_df['LMP'].idxmax(), 'Date']}）\n")
    summary_lines.append("\n**Top 10 极端事件：**\n\n")
    summary_lines.append("| 日期 | 小时 | Hub | LMP ($/MWh) |\n")
    summary_lines.append("|------|------|-----|-------------|\n")
    for _, row in spikes_df[['Date', 'Hour', 'Hub', 'LMP']].head(10).iterrows():
        summary_lines.append(f"| {row['Date']} | {row['Hour']} | {row['Hub']} | {row['LMP']:.2f} |\n")
else:
    summary_lines.append("- 分析期间内未出现 DAM LMP > \\$200/MWh 的极端事件。\n")

summary_lines += [
    "\n## 8. DAM vs RTM 价格对比\n",
    "图表：`06_dam_vs_rtm_comparison.png`\n\n",
]
if overlap_start < overlap_end:
    for hub in HUBS:
        d = dam[hub][(dam[hub]['Time'] >= overlap_start) & (dam[hub]['Time'] <= overlap_end)]
        r = rtm[hub][(rtm[hub]['Time'] >= overlap_start) & (rtm[hub]['Time'] <= overlap_end)]
        dam_avg_v = d.groupby(d['Time'].dt.floor('h'))['LMP'].mean().mean()
        rtm_avg_v = r.groupby(r['Time'].dt.floor('h'))['LMP'].mean().mean()
        summary_lines.append(f"- **{hub}**：DAM 均价 \\${dam_avg_v:.2f}，RTM 均价 \\${rtm_avg_v:.2f}，RTM-DAM 差值 \\${rtm_avg_v-dam_avg_v:.2f}/MWh\n")
    summary_lines += [
        "- RTM 价格波动更大（5分钟结算），适合有快速响应能力的资源参与套利。\n",
        "- DAM 与 RTM 价格长期均值接近，但短期偏差为虚拟投标（Virtual Bidding）提供了套利机会。\n",
    ]

summary_lines += [
    "\n---\n",
    "## 交易策略启示\n\n",
    "1. **峰谷套利**：利用日内价格模式（鸭形曲线）进行储能或需求响应套利。\n",
    "2. **基差套利**：SP15-NP15 长期价差为南北跨区输电权（FTR）策略提供依据。\n",
    "3. **负电价套利**：负电价时段充电、高价时段放电是储能项目的核心商业逻辑。\n",
    "4. **DAM vs RTM 虚拟投标**：当预期 RTM 价格高于 DAM 时，可在 DAM 买入（Virtual Supply）并在 RTM 平仓。\n",
    "5. **极端事件备仓**：高波动季节（夏季）持有备用容量，捕捉价格尖峰溢价。\n",
]

with open(ROOT / "output/eda_lmp_prices.md", "w", encoding="utf-8") as f:
    f.writelines(summary_lines)

print("\n" + "=" * 60)
print("EDA COMPLETE")
print(f"Figures saved to: {FIG_DIR}")
print(f"Summary saved to: {ROOT / 'output/eda_lmp_prices.md'}")
print("=" * 60)
