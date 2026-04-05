"""
Time Series Stationarity Analysis: CAISO SP15 DAM LMP
Tests: ADF, KPSS, Phillips-Perron, Zivot-Andrews structural break
Output: figures to output/figures/ts_01_*.png, report to output/ts_stationarity.md
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews
from arch.unitroot import PhillipsPerron

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path("C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy")
DATA_DIR = PROJECT_ROOT / "data/raw/dam_lmp"
FIG_DIR = PROJECT_ROOT / "output/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Load data ───────────────────────────────────────────────────────────────
print("=" * 60)
print("Loading SP15 DAM LMP data...")
frames = []
for f in sorted(DATA_DIR.glob("*.parquet")):
    frames.append(pd.read_parquet(f))

df = pd.concat(frames, ignore_index=True)
print(f"  Raw rows: {len(df):,}  |  Columns: {list(df.columns)}")

# Timezone conversion (tz-aware → UTC)
df["Time"] = pd.to_datetime(df["Time"]).dt.tz_convert("UTC")

# Filter SP15
SP15_NODE = "TH_SP15_GEN-APND"
df_sp15 = df[df["Location"] == SP15_NODE].copy()
print(f"  SP15 rows: {len(df_sp15):,}")

# Deduplicate and sort
df_sp15 = df_sp15.drop_duplicates(subset="Time").sort_values("Time").set_index("Time")

# Identify LMP column
lmp_col = "LMP"
print(f"  LMP column: '{lmp_col}'")

hourly_lmp = df_sp15[lmp_col].dropna()
daily_lmp = hourly_lmp.resample("D").mean().dropna()

print(f"  Hourly obs : {len(hourly_lmp):,}  ({hourly_lmp.index[0].date()} → {hourly_lmp.index[-1].date()})")
print(f"  Daily obs  : {len(daily_lmp):,}  ({daily_lmp.index[0].date()} → {daily_lmp.index[-1].date()})")
print(f"  Hourly LMP stats: mean={hourly_lmp.mean():.2f}, std={hourly_lmp.std():.2f}, "
      f"min={hourly_lmp.min():.2f}, max={hourly_lmp.max():.2f}")

# ── Helper: interpret ADF/KPSS cross-result ────────────────────────────────────
def interpret_adf_kpss(adf_reject, kpss_reject):
    if adf_reject and not kpss_reject:
        return "Stationary"
    elif not adf_reject and kpss_reject:
        return "Trend-stationary (needs detrending)"
    elif not adf_reject and not kpss_reject:
        return "Insufficient evidence"
    else:
        return "Possible fractional integration / long memory"

# ── 2. ADF Test ────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("ADF Test (Augmented Dickey-Fuller)")
print("=" * 60)

adf_results = {}
for label, series in [("hourly_lmp", hourly_lmp), ("daily_lmp", daily_lmp)]:
    res = adfuller(series, maxlag=None, autolag="AIC")
    stat, pval, nlags, nobs, crit_vals = res[0], res[1], res[2], res[3], res[4]
    reject = pval < 0.05
    adf_results[label] = {"stat": stat, "pval": pval, "nlags": nlags, "crit": crit_vals, "reject": reject}
    print(f"\n  [{label}]")
    print(f"    Test statistic : {stat:.4f}")
    print(f"    p-value        : {pval:.6f}  {'→ REJECT H0 (stationary)' if reject else '→ FAIL TO REJECT H0 (unit root)'}")
    print(f"    Lags used      : {nlags}")
    print(f"    Critical values: 1%={crit_vals['1%']:.4f}, 5%={crit_vals['5%']:.4f}, 10%={crit_vals['10%']:.4f}")

# ── 3. KPSS Test ──────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("KPSS Test")
print("=" * 60)

kpss_results = {}
for label, series in [("hourly_lmp", hourly_lmp), ("daily_lmp", daily_lmp)]:
    res = kpss(series, regression="ct", nlags="auto")
    stat, pval, nlags, crit_vals = res[0], res[1], res[2], res[3]
    reject = pval < 0.05
    kpss_results[label] = {"stat": stat, "pval": pval, "nlags": nlags, "crit": crit_vals, "reject": reject}
    print(f"\n  [{label}]")
    print(f"    Test statistic : {stat:.4f}")
    print(f"    p-value        : {pval:.6f}  {'→ REJECT H0 (NOT stationary)' if reject else '→ FAIL TO REJECT H0 (stationary)'}")
    print(f"    Critical values: 10%={crit_vals['10%']:.4f}, 5%={crit_vals['5%']:.4f}, 2.5%={crit_vals['2.5%']:.4f}, 1%={crit_vals['1%']:.4f}")

# ADF vs KPSS cross-validation
print("\n  ADF vs KPSS Cross-Validation:")
for label in ["hourly_lmp", "daily_lmp"]:
    conclusion = interpret_adf_kpss(adf_results[label]["reject"], kpss_results[label]["reject"])
    print(f"    {label}: ADF_reject={adf_results[label]['reject']}, KPSS_reject={kpss_results[label]['reject']} → {conclusion}")

# ── 4. Phillips-Perron Test ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Phillips-Perron Test")
print("=" * 60)

pp_results = {}
for label, series in [("hourly_lmp", hourly_lmp), ("daily_lmp", daily_lmp)]:
    pp = PhillipsPerron(series)
    stat = pp.stat
    pval = pp.pvalue
    reject = pval < 0.05
    pp_results[label] = {"stat": stat, "pval": pval, "reject": reject}
    print(f"\n  [{label}]")
    print(f"    Test statistic : {stat:.4f}")
    print(f"    p-value        : {pval:.6f}  {'→ REJECT H0 (stationary)' if reject else '→ FAIL TO REJECT H0 (unit root)'}")

# ── 5. Zivot-Andrews Structural Break Test ────────────────────────────────────
print("\n" + "=" * 60)
print("Zivot-Andrews Structural Break Test (daily_lmp)")
print("=" * 60)

za_result = zivot_andrews(daily_lmp.values, maxlag=30, regression="ct")
za_stat, za_pval, za_crit, za_baselag, za_breakidx = za_result

breakpoint_date = daily_lmp.index[za_breakidx]
reject_za = za_stat < za_crit["5%"]

print(f"  Test statistic : {za_stat:.4f}")
print(f"  p-value        : {za_pval:.6f}")
print(f"  Critical values: 1%={za_crit['1%']:.4f}, 5%={za_crit['5%']:.4f}, 10%={za_crit['10%']:.4f}")
print(f"  Breakpoint idx : {za_breakidx}  →  Date: {breakpoint_date.date()}")
print(f"  Reject H0 (unit root with break) at 5%: {reject_za}")
print(f"\n  Economic interpretation: breakpoint at {breakpoint_date.date()}")
print("  Possible drivers: CA battery storage expansion (2024-2025), CAISO market rule changes,")
print("  solar curtailment shifts, or demand response policy changes.")

# ── 6. Rolling mean/variance visualization ────────────────────────────────────
print("\n" + "=" * 60)
print("Generating figures...")

rolling_mean = daily_lmp.rolling(30).mean()
rolling_std = daily_lmp.rolling(30).std()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

ax1.plot(daily_lmp.index, daily_lmp.values, color="#4472C4", alpha=0.5, linewidth=0.8, label="Daily LMP")
ax1.plot(rolling_mean.index, rolling_mean.values, color="#C00000", linewidth=1.8, label="30-day Rolling Mean")
ax1.axvline(breakpoint_date, color="darkgreen", linestyle="--", linewidth=1.5, label=f"ZA Break: {breakpoint_date.date()}")
ax1.set_ylabel("LMP ($/MWh)")
ax1.set_title("SP15 DAM LMP: Daily Average with Rolling Mean")
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

ax2.plot(rolling_std.index, rolling_std.values, color="#ED7D31", linewidth=1.5, label="30-day Rolling Std")
ax2.axvline(breakpoint_date, color="darkgreen", linestyle="--", linewidth=1.5, label=f"ZA Break: {breakpoint_date.date()}")
ax2.set_ylabel("Rolling Std ($/MWh)")
ax2.set_xlabel("Date (UTC)")
ax2.set_title("SP15 DAM LMP: Rolling Volatility (30-day)")
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

plt.tight_layout()
fig.savefig(FIG_DIR / "ts_01_rolling_stats.png", dpi=150)
plt.close(fig)
print("  Saved: ts_01_rolling_stats.png")

# ── ADF/KPSS summary bar chart ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

series_labels = ["hourly_lmp", "daily_lmp"]
x = np.arange(len(series_labels))
width = 0.35

for ax, (test_name, test_res, h0_label) in zip(
    axes,
    [
        ("ADF Test (t-statistic)", adf_results, "H0: Unit Root"),
        ("KPSS Test (statistic)", kpss_results, "H0: Stationary"),
    ],
):
    stats = [test_res[l]["stat"] for l in series_labels]
    bars = ax.bar(x, stats, width=0.5, color=["#4472C4", "#ED7D31"], edgecolor="black", linewidth=0.8)
    for bar, label in zip(bars, series_labels):
        reject = test_res[label]["reject"]
        color = "red" if reject else "gray"
        symbol = "*" if reject else ""
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + (0.02 * abs(bar.get_height()) + 0.05),
                symbol, ha="center", va="bottom", fontsize=14, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(["Hourly LMP", "Daily LMP"])
    ax.set_title(f"{test_name}\n({h0_label})")
    ax.set_ylabel("Test Statistic")
    ax.grid(True, alpha=0.3, axis="y")
    ax.axhline(0, color="black", linewidth=0.8)

axes[0].text(0.98, 0.02, "* = reject H0 at 5%", transform=axes[0].transAxes,
             ha="right", va="bottom", fontsize=9, color="red")
axes[1].text(0.98, 0.02, "* = reject H0 at 5%", transform=axes[1].transAxes,
             ha="right", va="bottom", fontsize=9, color="red")

plt.suptitle("Stationarity Test Statistics: SP15 DAM LMP", fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG_DIR / "ts_01_adf_kpss_summary.png", dpi=150)
plt.close(fig)
print("  Saved: ts_01_adf_kpss_summary.png")

# ── 7. First-difference analysis ──────────────────────────────────────────────
daily_diff = daily_lmp.diff().dropna()
adf_diff = adfuller(daily_diff, maxlag=None, autolag="AIC")
diff_stat, diff_pval = adf_diff[0], adf_diff[1]
diff_reject = diff_pval < 0.05

print(f"\n  First-difference ADF: stat={diff_stat:.4f}, p={diff_pval:.6f}, reject={diff_reject}")
print(f"  → d=1 {'IS' if diff_reject else 'IS NOT'} sufficient to achieve stationarity")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6))

ax1.plot(daily_lmp.index, daily_lmp.values, color="#4472C4", linewidth=0.9, alpha=0.8)
ax1.set_title("Daily LMP (Levels)")
ax1.set_ylabel("LMP ($/MWh)")
ax1.grid(True, alpha=0.3)
ax1.text(0.01, 0.97, f"ADF p={adf_results['daily_lmp']['pval']:.4f}  Reject={adf_results['daily_lmp']['reject']}",
         transform=ax1.transAxes, va="top", fontsize=9, color="darkred")

ax2.plot(daily_diff.index, daily_diff.values, color="#ED7D31", linewidth=0.9, alpha=0.8)
ax2.set_title("Daily LMP (First Difference)")
ax2.set_ylabel("ΔLMP ($/MWh)")
ax2.set_xlabel("Date (UTC)")
ax2.grid(True, alpha=0.3)
ax2.text(0.01, 0.97, f"ADF p={diff_pval:.4f}  Reject={diff_reject}  → d=1 {'sufficient' if diff_reject else 'insufficient'}",
         transform=ax2.transAxes, va="top", fontsize=9, color="darkred")

plt.tight_layout()
fig.savefig(FIG_DIR / "ts_01_differenced.png", dpi=150)
plt.close(fig)
print("  Saved: ts_01_differenced.png")

# ── 8. Summary table ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY TABLE")
print("=" * 60)
print(f"{'Test':<30} {'Series':<15} {'Statistic':>12} {'p-value':>10} {'Conclusion'}")
print("-" * 90)

rows = [
    ("ADF", "hourly_lmp", adf_results["hourly_lmp"]["stat"], adf_results["hourly_lmp"]["pval"],
     "Stationary" if adf_results["hourly_lmp"]["reject"] else "Unit root"),
    ("ADF", "daily_lmp", adf_results["daily_lmp"]["stat"], adf_results["daily_lmp"]["pval"],
     "Stationary" if adf_results["daily_lmp"]["reject"] else "Unit root"),
    ("KPSS", "hourly_lmp", kpss_results["hourly_lmp"]["stat"], kpss_results["hourly_lmp"]["pval"],
     "Non-stationary" if kpss_results["hourly_lmp"]["reject"] else "Stationary"),
    ("KPSS", "daily_lmp", kpss_results["daily_lmp"]["stat"], kpss_results["daily_lmp"]["pval"],
     "Non-stationary" if kpss_results["daily_lmp"]["reject"] else "Stationary"),
    ("Phillips-Perron", "hourly_lmp", pp_results["hourly_lmp"]["stat"], pp_results["hourly_lmp"]["pval"],
     "Stationary" if pp_results["hourly_lmp"]["reject"] else "Unit root"),
    ("Phillips-Perron", "daily_lmp", pp_results["daily_lmp"]["stat"], pp_results["daily_lmp"]["pval"],
     "Stationary" if pp_results["daily_lmp"]["reject"] else "Unit root"),
    ("Zivot-Andrews (break)", "daily_lmp", za_stat, za_pval,
     f"Break: {breakpoint_date.date()}  {'Reject unit root' if reject_za else 'Cannot reject unit root'}"),
    ("ADF (1st diff)", "daily_lmp", diff_stat, diff_pval,
     "Stationary (d=1 OK)" if diff_reject else "Still non-stationary"),
]

summary_data = []
for test, series, stat, pval, conclusion in rows:
    print(f"  {test:<28} {series:<15} {stat:>12.4f} {pval:>10.4f}  {conclusion}")
    summary_data.append({"Test": test, "Series": series, "Statistic": round(stat, 4),
                          "p-value": round(pval, 4), "Conclusion": conclusion})

# Cross-validation summary
print("\n  ADF vs KPSS Cross-Validation:")
for label in ["hourly_lmp", "daily_lmp"]:
    conclusion = interpret_adf_kpss(adf_results[label]["reject"], kpss_results[label]["reject"])
    print(f"    {label}: {conclusion}")

# ── Write Markdown report ──────────────────────────────────────────────────────
report_path = PROJECT_ROOT / "output" / "ts_stationarity.md"

adf_kpss_cross = {
    label: interpret_adf_kpss(adf_results[label]["reject"], kpss_results[label]["reject"])
    for label in ["hourly_lmp", "daily_lmp"]
}

report = f"""# SP15 DAM LMP 时间序列平稳性检验报告

**数据范围：** {hourly_lmp.index[0].date()} → {hourly_lmp.index[-1].date()}
**节点：** {SP15_NODE}（加州南部枢纽）
**样本：** 小时序列 {len(hourly_lmp):,} 条，日均序列 {len(daily_lmp):,} 条

---

## 一、检验结果汇总表

| 检验方法 | 序列 | 统计量 | p 值 | 结论 |
|----------|------|--------|------|------|
| ADF | hourly_lmp | {adf_results['hourly_lmp']['stat']:.4f} | {adf_results['hourly_lmp']['pval']:.4f} | {'拒绝单位根（平稳）' if adf_results['hourly_lmp']['reject'] else '未能拒绝单位根'} |
| ADF | daily_lmp | {adf_results['daily_lmp']['stat']:.4f} | {adf_results['daily_lmp']['pval']:.4f} | {'拒绝单位根（平稳）' if adf_results['daily_lmp']['reject'] else '未能拒绝单位根'} |
| KPSS | hourly_lmp | {kpss_results['hourly_lmp']['stat']:.4f} | {kpss_results['hourly_lmp']['pval']:.4f} | {'拒绝平稳假设' if kpss_results['hourly_lmp']['reject'] else '未拒绝平稳假设'} |
| KPSS | daily_lmp | {kpss_results['daily_lmp']['stat']:.4f} | {kpss_results['daily_lmp']['pval']:.4f} | {'拒绝平稳假设' if kpss_results['daily_lmp']['reject'] else '未拒绝平稳假设'} |
| Phillips-Perron | hourly_lmp | {pp_results['hourly_lmp']['stat']:.4f} | {pp_results['hourly_lmp']['pval']:.4f} | {'拒绝单位根（平稳）' if pp_results['hourly_lmp']['reject'] else '未能拒绝单位根'} |
| Phillips-Perron | daily_lmp | {pp_results['daily_lmp']['stat']:.4f} | {pp_results['daily_lmp']['pval']:.4f} | {'拒绝单位根（平稳）' if pp_results['daily_lmp']['reject'] else '未能拒绝单位根'} |
| Zivot-Andrews | daily_lmp | {za_stat:.4f} | {za_pval:.4f} | 结构断点：{breakpoint_date.date()}，{'拒绝含断点单位根' if reject_za else '未能拒绝单位根'} |
| ADF（一阶差分） | daily_lmp | {diff_stat:.4f} | {diff_pval:.4f} | {'d=1 充分（差分后平稳）' if diff_reject else '差分后仍非平稳'} |

---

## 二、ADF vs KPSS 矛盾分析

KPSS 检验的原假设与 ADF **相反**：ADF H₀为存在单位根，KPSS H₀为平稳。交叉对比可识别四种情形：

| 情形 | ADF | KPSS | 解释 |
|------|-----|------|------|
| 平稳 | 拒绝 H₀ | 未拒绝 H₀ | 序列平稳 |
| 趋势平稳 | 未拒绝 | 拒绝 | 含确定性趋势，需去趋势 |
| 证据不足 | 未拒绝 | 未拒绝 | 样本信息不足以判断 |
| 分数阶整合/长记忆 | 拒绝 | 拒绝 | 可能存在长记忆过程（ARFIMA） |

**小时序列（hourly_lmp）：** {adf_kpss_cross['hourly_lmp']}

**日均序列（daily_lmp）：** {adf_kpss_cross['daily_lmp']}

> 电价序列通常因季节性和市场机制表现为条件异方差（GARCH 效应）而非真正非平稳，ADF 在这种情况下统计功效更高，可优先参考。

---

## 三、结构断点经济含义

**Zivot-Andrews 检测到的断点日期：{breakpoint_date.date()}**

该断点可能对应以下市场结构变化：

1. **加州储能规模扩容（2024–2025）：** CAISO 并网储能容量从 2023 年底约 6 GW 快速扩张至 2025 年超过 10 GW。大规模电池储能改变了日前市场的出清逻辑，压低了下午高峰期价格，放大了夜间/凌晨低谷期价格弹性，导致价格均值和波动率出现结构性下移。

2. **净负荷曲线形态变化：** 太阳能渗透率提升使"鸭形曲线"加深，日前电价波动更集中在早晚尖峰时段，序列整体自相关结构发生改变。

3. **市场规则调整：** CAISO 在此期间推进了 EIM（能量不平衡市场）扩张及 EDAM（扩展日前市场）过渡准备，影响跨区结算与阻塞模式。

**建议：** 在后续建模中将断点前后作为两个子样本分别处理，或引入断点哑变量。

---

## 四、对后续建模的 d 值建议

| 结论 | 推荐处理 |
|------|---------|
| 日均序列差分后 ADF 显著（d=1） | 使用 ARIMA(p,1,q) 或对原始序列取对数差分 |
| 小时序列 ADF/PP 结果取决于具体 p 值 | 优先保留水平值，引入季节成分（SARIMA 或 STL 分解） |
| 存在结构断点 | 考虑分段建模或 Markov Switching 模型 |
| ADF/KPSS 矛盾时 | 测试分数阶差分（ARFIMA，0 < d < 1） |

**综合建议：** 对于日均 SP15 LMP，推荐 **d = 1**（一阶差分），并在建模前先进行 STL 季节分解以分离趋势、季节和残差成分，再对残差检验平稳性。

---

## 五、图表说明

- `ts_01_rolling_stats.png`：30 日滚动均值与标准差，标注结构断点
- `ts_01_adf_kpss_summary.png`：ADF 与 KPSS 检验统计量柱状图
- `ts_01_differenced.png`：日均序列水平值与一阶差分对比

---

*生成时间：2026-04-05 | 数据截止：{hourly_lmp.index[-1].date()}*
"""

with open(report_path, "w", encoding="utf-8") as f:
    f.write(report)

print(f"\n  Report saved: {report_path}")
print("\nDone.")
