# -*- coding: utf-8 -*-
"""
EDA: Cross-dataset correlation analysis
CAISO DAM LMP vs Load vs Renewables (SP15 hub focus)
"""

import glob
import os
import sys
import warnings

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy"
DATA_RAW = os.path.join(ROOT, "data/raw")
FIG_DIR = os.path.join(ROOT, "output/figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# 1. Load all three datasets
# ─────────────────────────────────────────────

def load_parquets(folder):
    files = sorted(glob.glob(os.path.join(DATA_RAW, folder, "*.parquet")))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

print("Loading DAM LMP...")
lmp_raw = load_parquets("dam_lmp")

print("Loading load_actual...")
load_raw = load_parquets("load_actual")

print("Loading fuel_mix...")
fuel_raw = load_parquets("fuel_mix")

# ─────────────────────────────────────────────
# 2. Pivot LMP: keep SP15 and NP15
# ─────────────────────────────────────────────
lmp_pivot = (
    lmp_raw[lmp_raw["Location"].isin(["TH_SP15_GEN-APND", "TH_NP15_GEN-APND"])]
    .assign(
        hub=lambda d: d["Location"].str.extract(r"TH_(SP15|NP15)_GEN-APND")[0],
        ts=lambda d: d["Time"].dt.tz_convert("UTC").dt.floor("h").dt.tz_localize(None),
    )
    .groupby(["ts", "hub"])
    .agg(LMP=("LMP", "mean"), Congestion=("Congestion", "mean"))
    .unstack("hub")
)
lmp_pivot.columns = ["_".join(c) for c in lmp_pivot.columns]
lmp_pivot = lmp_pivot.reset_index().rename(columns={"ts": "ts"})

# ─────────────────────────────────────────────
# 3. Resample load to hourly
# ─────────────────────────────────────────────
load_hourly = (
    load_raw.assign(ts=lambda d: d["Time"].dt.tz_convert("UTC").dt.floor("h").dt.tz_localize(None))
    .groupby("ts")["Load"]
    .mean()
    .reset_index()
)

# ─────────────────────────────────────────────
# 4. Resample fuel_mix to hourly
# ─────────────────────────────────────────────
fuel_hourly = (
    fuel_raw.assign(ts=lambda d: d["Time"].dt.tz_convert("UTC").dt.floor("h").dt.tz_localize(None))
    .groupby("ts")[["Solar", "Wind", "Natural Gas", "Nuclear", "Large Hydro",
                    "Geothermal", "Batteries", "Imports"]]
    .mean()
    .reset_index()
)

# ─────────────────────────────────────────────
# 5. Merge everything
# ─────────────────────────────────────────────
df = (
    lmp_pivot
    .merge(load_hourly, on="ts", how="inner")
    .merge(fuel_hourly, on="ts", how="inner")
)
df["NetLoad"] = df["Load"] - df["Solar"] - df["Wind"]
df["hour"] = df["ts"].dt.hour
df["month"] = df["ts"].dt.month
df["is_peak"] = df["hour"].between(7, 22)  # HE07-22 inclusive

print(f"\nMerged dataset: {df.shape[0]} hourly rows, {df['ts'].min()} to {df['ts'].max()}")
print(df[["LMP_SP15", "LMP_NP15", "Load", "Solar", "Wind", "NetLoad"]].describe().round(2))

# ─────────────────────────────────────────────
# 6. Scatter: SP15 LMP vs Load
# ─────────────────────────────────────────────
print("\n--- LMP vs Load ---")
slope, intercept, r, p, _ = stats.linregress(df["Load"], df["LMP_SP15"])
r2 = r**2
print(f"  R^2 = {r2:.4f}, slope = {slope:.4f}, p = {p:.3e}")

fig, ax = plt.subplots(figsize=(12, 6))
ax.scatter(df["Load"], df["LMP_SP15"], alpha=0.1, s=8, color="steelblue")
x_line = np.linspace(df["Load"].min(), df["Load"].max(), 200)
ax.plot(x_line, slope * x_line + intercept, color="red", linewidth=2,
        label=f"OLS  R^2={r2:.3f}")
ax.set_xlabel("System Load (MW)", fontsize=12)
ax.set_ylabel("SP15 DAM LMP ($/MWh)", fontsize=12)
ax.set_title("SP15 LMP vs System Load", fontsize=14)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "corr_lmp_vs_load.png"), dpi=150)
plt.close()

# ─────────────────────────────────────────────
# 7. Scatter: LMP vs Solar
# ─────────────────────────────────────────────
print("\n--- LMP vs Solar ---")
slope_s, intercept_s, r_s, p_s, _ = stats.linregress(df["Solar"], df["LMP_SP15"])
r2_s = r_s**2
print(f"  R^2 = {r2_s:.4f}, slope = {slope_s:.4f}, p = {p_s:.3e}")

fig, ax = plt.subplots(figsize=(12, 6))
ax.scatter(df["Solar"], df["LMP_SP15"], alpha=0.1, s=8, color="orange")
x_line = np.linspace(df["Solar"].min(), df["Solar"].max(), 200)
ax.plot(x_line, slope_s * x_line + intercept_s, color="red", linewidth=2,
        label=f"OLS  R^2={r2_s:.3f}")
ax.set_xlabel("Solar Generation (MW)", fontsize=12)
ax.set_ylabel("SP15 DAM LMP ($/MWh)", fontsize=12)
ax.set_title("SP15 LMP vs Solar Generation (inverse relationship)", fontsize=14)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "corr_lmp_vs_solar.png"), dpi=150)
plt.close()

# ─────────────────────────────────────────────
# 8. Scatter: LMP vs Net Load
# ─────────────────────────────────────────────
print("\n--- LMP vs Net Load ---")
slope_n, intercept_n, r_n, p_n, _ = stats.linregress(df["NetLoad"], df["LMP_SP15"])
r2_n = r_n**2
print(f"  R^2 = {r2_n:.4f}, slope = {slope_n:.4f}, p = {p_n:.3e}")

fig, ax = plt.subplots(figsize=(12, 6))
ax.scatter(df["NetLoad"], df["LMP_SP15"], alpha=0.1, s=8, color="green")
x_line = np.linspace(df["NetLoad"].min(), df["NetLoad"].max(), 200)
ax.plot(x_line, slope_n * x_line + intercept_n, color="red", linewidth=2,
        label=f"OLS  R^2={r2_n:.3f}")
ax.set_xlabel("Net Load (MW = Load - Solar - Wind)", fontsize=12)
ax.set_ylabel("SP15 DAM LMP ($/MWh)", fontsize=12)
ax.set_title("SP15 LMP vs Net Load", fontsize=14)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "corr_lmp_vs_netload.png"), dpi=150)
plt.close()

# ─────────────────────────────────────────────
# 9. Correlation heatmap
# ─────────────────────────────────────────────
heat_cols = ["LMP_SP15", "LMP_NP15", "Load", "Solar", "Wind", "NetLoad"]
corr = df[heat_cols].corr()
print("\n--- Correlation Matrix ---")
print(corr.round(3))

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.zeros_like(corr, dtype=bool)
np.fill_diagonal(mask, True)
sns.heatmap(corr, annot=True, fmt=".3f", cmap="RdBu_r", center=0,
            vmin=-1, vmax=1, ax=ax, linewidths=0.5,
            annot_kws={"size": 11})
ax.set_title("Correlation Matrix: LMP, Load, Solar, Wind, Net Load", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "corr_heatmap.png"), dpi=150)
plt.close()

# ─────────────────────────────────────────────
# 10. Peak vs Off-peak LMP-Load relationship
# ─────────────────────────────────────────────
print("\n--- Peak vs Off-Peak ---")
for label, subset in [("Peak (HE07-22)", df[df["is_peak"]]),
                       ("Off-Peak", df[~df["is_peak"]])]:
    sl, ic, r_, _, _ = stats.linregress(subset["Load"], subset["LMP_SP15"])
    print(f"  {label}: R^2={r_**2:.4f}, slope={sl:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
for ax, (label, subset, color) in zip(
    axes,
    [("Peak (HE07-22)", df[df["is_peak"]], "steelblue"),
     ("Off-Peak", df[~df["is_peak"]], "slateblue")]
):
    sl, ic, r_, _, _ = stats.linregress(subset["Load"], subset["LMP_SP15"])
    ax.scatter(subset["Load"], subset["LMP_SP15"], alpha=0.1, s=6, color=color)
    x_line = np.linspace(subset["Load"].min(), subset["Load"].max(), 200)
    ax.plot(x_line, sl * x_line + ic, color="red", linewidth=2,
            label=f"R^2={r_**2:.3f}")
    ax.set_xlabel("System Load (MW)", fontsize=11)
    ax.set_ylabel("SP15 LMP ($/MWh)", fontsize=11)
    ax.set_title(label, fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
plt.suptitle("LMP vs Load: Peak vs Off-Peak Segmentation", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "corr_peak_offpeak.png"), dpi=150, bbox_inches="tight")
plt.close()

# ─────────────────────────────────────────────
# 11. Monthly correlation: SP15 LMP vs Load
# ─────────────────────────────────────────────
monthly_corr = (
    df.groupby("month")
    .apply(lambda g: g["LMP_SP15"].corr(g["Load"]))
    .reset_index()
    .rename(columns={0: "corr_lmp_load"})
)
print("\n--- Monthly Correlation SP15 LMP vs Load ---")
print(monthly_corr.to_string(index=False))

month_names = {4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep",
               10: "Oct", 11: "Nov", 12: "Dec", 1: "Jan", 2: "Feb", 3: "Mar"}

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(monthly_corr["month"], monthly_corr["corr_lmp_load"],
        marker="o", linewidth=2, markersize=8, color="steelblue")
ax.axhline(0, color="gray", linestyle="--", linewidth=1)
ax.set_xticks(monthly_corr["month"])
ax.set_xticklabels([month_names.get(m, str(m)) for m in monthly_corr["month"]])
ax.set_xlabel("Month", fontsize=12)
ax.set_ylabel("Pearson Correlation (SP15 LMP vs Load)", fontsize=12)
ax.set_title("Monthly Variation in LMP-Load Correlation", fontsize=14)
ax.set_ylim(-0.1, 1.0)
ax.grid(alpha=0.3)
for _, row in monthly_corr.iterrows():
    ax.annotate(f"{row['corr_lmp_load']:.2f}",
                (row["month"], row["corr_lmp_load"]),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "corr_monthly_lmp_load.png"), dpi=150)
plt.close()

# ─────────────────────────────────────────────
# 12. Congestion vs Load level
# ─────────────────────────────────────────────
print("\n--- Congestion vs Load ---")
cong_col = "Congestion_SP15"
if cong_col not in df.columns:
    cong_col = [c for c in df.columns if "Congestion" in c][0]

slope_c, intercept_c, r_c, p_c, _ = stats.linregress(df["Load"], df[cong_col])
print(f"  Congestion R^2 vs Load = {r_c**2:.4f}")

# Load bins for mean congestion
df["load_bin"] = pd.cut(df["Load"], bins=20)
cong_by_load = df.groupby("load_bin", observed=True)[cong_col].agg(["mean", "std"]).reset_index()
bin_mid = cong_by_load["load_bin"].apply(lambda x: x.mid)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
ax0 = axes[0]
ax0.scatter(df["Load"], df[cong_col], alpha=0.1, s=6, color="coral")
x_line = np.linspace(df["Load"].min(), df["Load"].max(), 200)
ax0.plot(x_line, slope_c * x_line + intercept_c, color="darkred", linewidth=2,
         label=f"R^2={r_c**2:.3f}")
ax0.set_xlabel("System Load (MW)", fontsize=11)
ax0.set_ylabel("Congestion Component ($/MWh)", fontsize=11)
ax0.set_title("SP15 Congestion vs Load", fontsize=13)
ax0.legend(fontsize=10)
ax0.grid(alpha=0.3)

ax1 = axes[1]
ax1.bar(range(len(bin_mid)), cong_by_load["mean"], color="coral", alpha=0.7)
ax1.errorbar(range(len(bin_mid)), cong_by_load["mean"],
             yerr=cong_by_load["std"], fmt="none", color="darkred", capsize=3)
ax1.set_xticks(range(0, len(bin_mid), 4))
ax1.set_xticklabels([f"{bin_mid.iloc[i]/1000:.0f}k" for i in range(0, len(bin_mid), 4)], fontsize=9)
ax1.set_xlabel("Load Bin (MW)", fontsize=11)
ax1.set_ylabel("Mean Congestion ($/MWh)", fontsize=11)
ax1.set_title("Mean Congestion by Load Level", fontsize=13)
ax1.grid(alpha=0.3, axis="y")
ax1.axhline(0, color="black", linewidth=0.8)

plt.suptitle("Congestion Component Analysis", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "corr_congestion_vs_load.png"), dpi=150, bbox_inches="tight")
plt.close()

print("\nAll figures saved to:", FIG_DIR)
print("\nDone.")
