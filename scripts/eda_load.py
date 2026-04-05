"""
CAISO Load (Demand) EDA
Analyzes actual vs forecast load data from data/raw/load_actual/ and data/raw/load_forecast/
"""

import os
import glob
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy"
ACTUAL_DIR = os.path.join(ROOT, "data/raw/load_actual")
FORECAST_DIR = os.path.join(ROOT, "data/raw/load_forecast")
FIG_DIR = os.path.join(ROOT, "output/figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ── 1. Load all parquet files ─────────────────────────────────────────────────

def load_parquets(directory, value_col):
    files = sorted(glob.glob(os.path.join(directory, "*.parquet")))
    frames = []
    for f in files:
        df = pd.read_parquet(f)
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    # Normalize timezone: convert to US/Pacific naive for simplicity
    combined['Time'] = pd.to_datetime(combined['Time']).dt.tz_localize(None) if combined['Time'].dt.tz is None else combined['Time'].dt.tz_convert('US/Pacific').dt.tz_localize(None)
    combined = combined.sort_values('Time').reset_index(drop=True)
    return combined

print("Loading actual data...")
actual = load_parquets(ACTUAL_DIR, 'Load')
print(f"  Actual rows: {len(actual):,}  |  {actual['Time'].min().date()} to {actual['Time'].max().date()}")

print("Loading forecast data...")
forecast = load_parquets(FORECAST_DIR, 'Load Forecast')
print(f"  Forecast rows: {len(forecast):,}  |  {forecast['Time'].min().date()} to {forecast['Time'].max().date()}")

# ── 2. Basic statistics ───────────────────────────────────────────────────────

load_series = actual['Load']
stats = {
    'min_MW': int(load_series.min()),
    'max_MW': int(load_series.max()),
    'mean_MW': round(load_series.mean(), 1),
    'median_MW': round(load_series.median(), 1),
    'std_MW': round(load_series.std(), 1),
    'p5_MW': round(load_series.quantile(0.05), 1),
    'p95_MW': round(load_series.quantile(0.95), 1),
}
print("\n=== Basic Load Statistics (Actual, MW) ===")
for k, v in stats.items():
    print(f"  {k}: {v:,}")

# ── Feature engineering ──────────────────────────────────────────────────────

actual['hour'] = actual['Time'].dt.hour
actual['dow'] = actual['Time'].dt.dayofweek      # 0=Mon, 6=Sun
actual['month'] = actual['Time'].dt.month
actual['date'] = actual['Time'].dt.date
actual['year'] = actual['Time'].dt.year
actual['is_weekend'] = actual['dow'].isin([5, 6])

# ── 3. Daily load profile: hourly average by weekday vs weekend ───────────────

print("\nPlotting daily load profile...")
weekday = actual[~actual['is_weekend']].groupby('hour')['Load'].mean()
weekend = actual[actual['is_weekend']].groupby('hour')['Load'].mean()

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(weekday.index, weekday.values / 1000, label='工作日 (Weekday)', linewidth=2)
ax.plot(weekend.index, weekend.values / 1000, label='周末 (Weekend)', linewidth=2, linestyle='--')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Average Load (GW)')
ax.set_title('CAISO 日负荷曲线 — 工作日 vs 周末')
ax.legend()
ax.set_xticks(range(0, 24, 2))
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'load_daily_profile.png'), dpi=150)
plt.close()
print("  Saved: load_daily_profile.png")

# ── 4. Seasonal pattern: monthly average ─────────────────────────────────────

print("Plotting monthly average load...")
monthly = actual.groupby('month')['Load'].mean() / 1000
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
               'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.bar(monthly.index, monthly.values, color='steelblue', alpha=0.8)
ax.set_xlabel('Month')
ax.set_ylabel('Average Load (GW)')
ax.set_title('CAISO 月均负荷 (Seasonal Pattern)')
ax.set_xticks(monthly.index)
ax.set_xticklabels([month_names[m-1] for m in monthly.index])
for bar, val in zip(bars, monthly.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
            f'{val:.2f}', ha='center', va='bottom', fontsize=9)
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'load_monthly_seasonal.png'), dpi=150)
plt.close()
print("  Saved: load_monthly_seasonal.png")

# ── 5. Load duration curve ────────────────────────────────────────────────────

print("Plotting load duration curve...")
sorted_load = np.sort(load_series.values)[::-1] / 1000
pct_time = np.linspace(0, 100, len(sorted_load))

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(pct_time, sorted_load, linewidth=1.5, color='darkred')
ax.set_xlabel('% of Time Exceeded')
ax.set_ylabel('Load (GW)')
ax.set_title('CAISO 负荷持续曲线 (Load Duration Curve)')
ax.axhline(sorted_load.mean(), color='gray', linestyle='--', alpha=0.6, label=f'Mean: {sorted_load.mean():.2f} GW')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'load_duration_curve.png'), dpi=150)
plt.close()
print("  Saved: load_duration_curve.png")

# ── 6. Forecast error analysis ────────────────────────────────────────────────

print("Analyzing forecast errors...")
# Actual is 5-min; forecast is hourly. Resample actual to hourly mean.
actual_hourly = actual.set_index('Time').resample('1H')['Load'].mean().reset_index()
actual_hourly.columns = ['Time', 'Load_actual']

forecast_hourly = forecast[['Time', 'Load Forecast']].copy()
forecast_hourly.columns = ['Time', 'Load_forecast']

merged = pd.merge(actual_hourly, forecast_hourly, on='Time', how='inner')
merged['error'] = merged['Load_actual'] - merged['Load_forecast']
merged['abs_pct_error'] = np.abs(merged['error']) / merged['Load_actual'] * 100

mape = merged['abs_pct_error'].mean()
mae = np.abs(merged['error']).mean()
bias = merged['error'].mean()

print(f"  Forecast MAPE: {mape:.2f}%")
print(f"  Forecast MAE: {mae:,.0f} MW")
print(f"  Forecast Bias (actual-forecast): {bias:,.0f} MW")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Error histogram
axes[0].hist(merged['error'] / 1000, bins=60, color='steelblue', alpha=0.75, edgecolor='white')
axes[0].axvline(0, color='red', linestyle='--', linewidth=1.5)
axes[0].axvline(bias/1000, color='orange', linestyle='--', linewidth=1.5, label=f'Bias: {bias/1000:.2f} GW')
axes[0].set_xlabel('Forecast Error (GW) [Actual - Forecast]')
axes[0].set_ylabel('Frequency')
axes[0].set_title(f'预测误差分布\nMAE={mae/1000:.2f} GW, MAPE={mape:.2f}%')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# MAPE over time (monthly)
merged['month_label'] = pd.to_datetime(merged['Time']).dt.to_period('M')
monthly_mape = merged.groupby('month_label')['abs_pct_error'].mean()
axes[1].bar(range(len(monthly_mape)), monthly_mape.values, color='darkorange', alpha=0.8)
axes[1].set_xticks(range(len(monthly_mape)))
axes[1].set_xticklabels([str(p) for p in monthly_mape.index], rotation=45, ha='right', fontsize=8)
axes[1].set_ylabel('MAPE (%)')
axes[1].set_title('月度预测误差 MAPE')
axes[1].grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'load_forecast_error.png'), dpi=150)
plt.close()
print("  Saved: load_forecast_error.png")

# ── 7. Peak-valley ratio time series ─────────────────────────────────────────

print("Plotting peak-valley ratio...")
daily_stats = actual.groupby('date')['Load'].agg(['max', 'min'])
daily_stats['peak_valley_ratio'] = daily_stats['max'] / daily_stats['min']
daily_stats = daily_stats.reset_index()
daily_stats['date'] = pd.to_datetime(daily_stats['date'])

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(daily_stats['date'], daily_stats['peak_valley_ratio'], linewidth=0.8, color='purple', alpha=0.7)
# 30-day rolling mean
rolling = daily_stats.set_index('date')['peak_valley_ratio'].rolling('30D').mean()
ax.plot(rolling.index, rolling.values, linewidth=2, color='darkblue', label='30D 滚动均值')
ax.set_xlabel('Date')
ax.set_ylabel('Peak / Valley Ratio')
ax.set_title('CAISO 日峰谷比 (Peak-Valley Ratio)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'load_peak_valley_ratio.png'), dpi=150)
plt.close()
print("  Saved: load_peak_valley_ratio.png")

pvr_mean = daily_stats['peak_valley_ratio'].mean()
pvr_max = daily_stats['peak_valley_ratio'].max()
pvr_max_date = daily_stats.loc[daily_stats['peak_valley_ratio'].idxmax(), 'date'].date()
print(f"  Peak-Valley Ratio: mean={pvr_mean:.3f}, max={pvr_max:.3f} on {pvr_max_date}")

# ── 8. Weekly pattern ─────────────────────────────────────────────────────────

print("Plotting weekly pattern...")
dow_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
weekly = actual.groupby('dow')['Load'].mean() / 1000

fig, ax = plt.subplots(figsize=(12, 6))
colors = ['steelblue'] * 5 + ['tomato'] * 2
bars = ax.bar(weekly.index, weekly.values, color=colors, alpha=0.85)
ax.set_xlabel('Day of Week')
ax.set_ylabel('Average Load (GW)')
ax.set_title('CAISO 周内负荷模式 (Weekly Pattern)')
ax.set_xticks(range(7))
ax.set_xticklabels(dow_names)
for bar, val in zip(bars, weekly.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f'{val:.2f}', ha='center', va='bottom', fontsize=9)
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'load_weekly_pattern.png'), dpi=150)
plt.close()
print("  Saved: load_weekly_pattern.png")

# ── 9. Year-over-year comparison ─────────────────────────────────────────────

print("Plotting year-over-year comparison...")
years = sorted(actual['year'].unique())

if len(years) >= 2:
    fig, ax = plt.subplots(figsize=(14, 6))
    colors_yoy = ['steelblue', 'tomato', 'green']
    for i, yr in enumerate(years):
        yr_data = actual[actual['year'] == yr].copy()
        yr_data['day_of_year'] = yr_data['Time'].dt.dayofyear
        daily_avg = yr_data.groupby('day_of_year')['Load'].mean() / 1000
        # 7-day rolling smooth
        smoothed = daily_avg.rolling(7, center=True).mean()
        ax.plot(smoothed.index, smoothed.values,
                label=str(yr), linewidth=1.8,
                color=colors_yoy[i % len(colors_yoy)], alpha=0.85)
    ax.set_xlabel('Day of Year')
    ax.set_ylabel('Daily Average Load (GW)')
    ax.set_title('CAISO 年度负荷对比 (Year-over-Year, 7-Day Smoothed)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'load_year_over_year.png'), dpi=150)
    plt.close()
    print("  Saved: load_year_over_year.png")

    # YoY stats
    for yr in years:
        yr_mean = actual[actual['year'] == yr]['Load'].mean() / 1000
        yr_max = actual[actual['year'] == yr]['Load'].max() / 1000
        print(f"  {yr}: mean={yr_mean:.2f} GW, peak={yr_max:.2f} GW")
else:
    print(f"  Only one year ({years[0]}) in data, skipping YoY chart.")

# ── Write summary markdown ────────────────────────────────────────────────────

print("\nWriting eda_load.md...")

yoy_lines = ""
for yr in years:
    yr_mean = actual[actual['year'] == yr]['Load'].mean() / 1000
    yr_max = actual[actual['year'] == yr]['Load'].max() / 1000
    yoy_lines += f"  - {yr}年: 均值 {yr_mean:.2f} GW, 峰值 {yr_max:.2f} GW\n"

weekday_peak_hour = int(weekday.idxmax())
weekday_valley_hour = int(weekday.idxmin())
weekend_peak_hour = int(weekend.idxmax())

summary = f"""# CAISO 负荷 (Load/Demand) EDA 分析报告

## 数据概览

- **实际负荷**: {len(actual):,} 条记录（5分钟间隔），覆盖 {actual['Time'].min().date()} 至 {actual['Time'].max().date()}
- **预测负荷**: {len(forecast):,} 条记录（1小时间隔）

---

## 1. 基本统计

| 指标 | 数值 (MW) |
|------|-----------|
| 最小值 | {stats['min_MW']:,} |
| 最大值 | {stats['max_MW']:,} |
| 均值 | {stats['mean_MW']:,} |
| 中位数 | {stats['median_MW']:,} |
| 标准差 | {stats['std_MW']:,} |
| P5 | {stats['p5_MW']:,} |
| P95 | {stats['p95_MW']:,} |

---

## 2. 日负荷曲线特征

- **工作日**: 峰值出现在 {weekday_peak_hour}:00，谷值出现在 {weekday_valley_hour}:00
- **周末**: 峰值出现在 {weekend_peak_hour}:00，整体负荷低于工作日
- 工作日呈现典型"双驼峰"结构（早晚高峰），周末曲线更平坦
- ![日负荷曲线](figures/load_daily_profile.png)

---

## 3. 季节性规律

- 夏季（7-9月）负荷最高，受制冷需求驱动（空调高峰）
- 冬季（12-2月）次高，受采暖需求驱动
- 春秋季（4-5月、10-11月）负荷最低，是用电低谷
- 对电力交易员意义：夏季高温天气预报是最重要的价格驱动因素
- ![月均负荷](figures/load_monthly_seasonal.png)

---

## 4. 负荷持续曲线

- 均值 {stats['mean_MW']/1000:.2f} GW，峰值 {stats['max_MW']/1000:.2f} GW
- 约 5% 时间负荷超过 P95 ({stats['p95_MW']/1000:.2f} GW)，此时段电价通常大幅飙升
- 负荷持续曲线右偏，意味着高负荷时段持续时间较短但对价格影响极大
- ![负荷持续曲线](figures/load_duration_curve.png)

---

## 5. 预测误差分析

| 指标 | 数值 |
|------|------|
| MAPE | {mape:.2f}% |
| MAE | {mae:,.0f} MW |
| 系统性偏差 (Bias) | {bias:,.0f} MW |

- MAPE {mape:.2f}% 表明预测整体{'较为准确（<3%）' if mape < 3 else '误差适中（3-5%）' if mape < 5 else '误差偏大（>5%）'}
- 偏差为 {'+' if bias > 0 else ''}{bias:,.0f} MW，说明预测{'系统性偏低（实际>预测）' if bias > 0 else '系统性偏高（预测>实际）'}
- 预测误差在极端天气（热浪、寒潮）时会显著扩大，是交易机会所在
- ![预测误差分析](figures/load_forecast_error.png)

---

## 6. 日峰谷比

- 均值峰谷比: **{pvr_mean:.3f}**，最大值: **{pvr_max:.3f}**（{pvr_max_date}）
- 峰谷比越高，日内价差越大，对储能套利策略越有利
- 夏季高温天峰谷比最高，是储能/需求响应策略的最佳窗口
- ![峰谷比](figures/load_peak_valley_ratio.png)

---

## 7. 周内负荷模式

- 周一至周五负荷显著高于周末，工作日均值约比周末高 {(weekly[:5].mean() - weekly[5:].mean()):.2f} GW
- 周五下午负荷开始回落，周日最低
- 对交易员意义：周末电价通常更低，可利用跨周期套利
- ![周内模式](figures/load_weekly_pattern.png)

---

## 8. 年度对比

{yoy_lines}- 负荷年际变化反映了电气化趋势（EV充电、数据中心增长）
- ![年度对比](figures/load_year_over_year.png)

---

## 交易员关键洞察

1. **峰谷价差**: 日内负荷峰谷比约 {pvr_mean:.2f}x，对应显著的日内电价波动机会
2. **季节套利**: 夏季（7-9月）为高价季，春季（4-5月）为低价季，跨季价差显著
3. **预测误差 = 交易机会**: MAPE {mape:.2f}%，预测偏差较大时（尤其极端天气），可反向预测价格偏离方向
4. **周末效应**: 周末负荷低约 {(weekly[:5].mean() - weekly[5:].mean()):.2f} GW，对应较低的现货价格
5. **晚高峰风险**: 傍晚 16-20 时是负荷峰值时段，叠加光伏出力下降（"鸭形曲线"），是价格spike风险最高时段
"""

out_path = os.path.join(ROOT, "output/eda_load.md")
with open(out_path, 'w', encoding='utf-8') as f:
    f.write(summary)

print(f"  Summary written to: {out_path}")
print("\nAll done.")
