"""
CAISO Renewables EDA Script
Analyzes fuel mix and battery storage data for electricity trading interview prep.
"""

import glob
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy"
FUEL_DIR = os.path.join(ROOT, "data/raw/fuel_mix")
STOR_DIR = os.path.join(ROOT, "data/raw/storage")
FIG_DIR  = os.path.join(ROOT, "output/figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ── 1. Load data ───────────────────────────────────────────────────────────────
print("Loading fuel mix data …")
fuel_files = sorted(glob.glob(os.path.join(FUEL_DIR, "*.parquet")))
fm = pd.concat([pd.read_parquet(f) for f in fuel_files], ignore_index=True)
fm["Time"] = pd.to_datetime(fm["Time"], utc=True).dt.tz_convert("US/Pacific")
fm = fm.sort_values("Time").drop_duplicates("Time").reset_index(drop=True)

print("Loading storage data …")
stor_files = sorted(glob.glob(os.path.join(STOR_DIR, "*.parquet")))
st = pd.concat([pd.read_parquet(f) for f in stor_files], ignore_index=True)
st["Time"] = pd.to_datetime(st["Time"], utc=True).dt.tz_convert("US/Pacific")
st = st.sort_values("Time").drop_duplicates("Time").reset_index(drop=True)

# Derived columns
FUEL_TYPES = ["Solar", "Wind", "Geothermal", "Biomass", "Biogas",
              "Small Hydro", "Coal", "Nuclear", "Natural Gas",
              "Large Hydro", "Batteries", "Imports", "Other"]
RENEWABLE_TYPES = ["Solar", "Wind", "Geothermal", "Biomass", "Biogas", "Small Hydro"]

fm["Total"] = fm[FUEL_TYPES].clip(lower=0).sum(axis=1)
fm["Renewables"] = fm[RENEWABLE_TYPES].clip(lower=0).sum(axis=1)
fm["NetLoad"] = fm["Total"] - fm["Solar"].clip(lower=0) - fm["Wind"].clip(lower=0)
fm["Month"] = fm["Time"].dt.to_period("M")
fm["Hour"] = fm["Time"].dt.hour
fm["Date"] = fm["Time"].dt.date

print(f"Fuel mix: {fm['Time'].min()} → {fm['Time'].max()}  rows={len(fm):,}")
print(f"Storage:  {st['Time'].min()} → {st['Time'].max()}  rows={len(st):,}")

# ── Color palette ──────────────────────────────────────────────────────────────
FUEL_COLORS = {
    "Solar":       "#FFD700",
    "Wind":        "#4FC3F7",
    "Geothermal":  "#A5D6A7",
    "Biomass":     "#8D6E63",
    "Biogas":      "#BCAAA4",
    "Small Hydro": "#80DEEA",
    "Coal":        "#616161",
    "Nuclear":     "#CE93D8",
    "Natural Gas": "#FF8A65",
    "Large Hydro": "#29B6F6",
    "Batteries":   "#66BB6A",
    "Imports":     "#B0BEC5",
    "Other":       "#EEEEEE",
}

def savefig(name):
    path = os.path.join(FIG_DIR, f"renew_{name}.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

# ── 2. Generation mix overview ─────────────────────────────────────────────────
print("\n[1] Generation mix overview …")
avg_mw = fm[FUEL_TYPES].clip(lower=0).mean().sort_values()
fig, ax = plt.subplots(figsize=(12, 6))
colors = [FUEL_COLORS.get(f, "#999") for f in avg_mw.index]
bars = ax.barh(avg_mw.index, avg_mw.values, color=colors, edgecolor="white", linewidth=0.5)
ax.set_xlabel("Average Generation (MW)")
ax.set_title("CAISO Average Generation by Fuel Type", fontsize=14, fontweight="bold")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
for bar, val in zip(bars, avg_mw.values):
    ax.text(val + 50, bar.get_y() + bar.get_height()/2,
            f"{val:,.0f} MW", va="center", fontsize=8)
plt.tight_layout()
savefig("01_generation_mix_avg")

for fuel, val in avg_mw.sort_values(ascending=False).items():
    print(f"  {fuel:15s}: {val:8,.0f} MW")

# ── 3. Renewable share trend (monthly) ────────────────────────────────────────
print("\n[2] Renewable share trend …")
monthly = fm.groupby("Month")[FUEL_TYPES + ["Total", "Renewables"]].mean()
monthly["RenewShare"] = monthly["Renewables"] / monthly["Total"] * 100
monthly["SolarShare"] = monthly["Solar"].clip(lower=0) / monthly["Total"] * 100
monthly["WindShare"]  = monthly["Wind"].clip(lower=0) / monthly["Total"] * 100

fig, ax = plt.subplots(figsize=(12, 6))
x = range(len(monthly))
ax.plot(x, monthly["RenewShare"], "o-", color="#2E7D32", lw=2.5, label="Total Renewables")
ax.plot(x, monthly["SolarShare"], "s--", color="#FFD700", lw=1.8, label="Solar")
ax.plot(x, monthly["WindShare"],  "^--", color="#4FC3F7", lw=1.8, label="Wind")
ax.fill_between(x, monthly["RenewShare"], alpha=0.12, color="#2E7D32")
ax.set_xticks(x)
ax.set_xticklabels([str(m) for m in monthly.index], rotation=45, ha="right", fontsize=8)
ax.set_ylabel("Share of Total Generation (%)")
ax.set_title("CAISO Monthly Renewable Share", fontsize=14, fontweight="bold")
ax.legend()
ax.yaxis.set_major_formatter(mticker.PercentFormatter())
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
savefig("02_renewable_share_trend")

print(f"  Max renewable share: {monthly['RenewShare'].max():.1f}% ({monthly['RenewShare'].idxmax()})")
print(f"  Min renewable share: {monthly['RenewShare'].min():.1f}% ({monthly['RenewShare'].idxmin()})")

# ── 4. Duck Curve – recent April weekday ──────────────────────────────────────
print("\n[3] Duck Curve …")
# Find a recent April Tuesday or Wednesday in the data
april_days = fm[fm["Time"].dt.month == 4].copy()
april_days = april_days[april_days["Time"].dt.dayofweek.between(1, 3)]  # Tue-Thu
april_days["DateOnly"] = april_days["Time"].dt.date
# Pick most recent such day with full 24h coverage
day_counts = april_days.groupby("DateOnly").size()
full_days = day_counts[day_counts >= 100].index  # at least 100 5-min intervals
duck_day = max(full_days)

duck = april_days[april_days["DateOnly"] == duck_day].copy()
duck_hourly = duck.groupby("Hour")[["Total", "NetLoad", "Solar"]].mean()

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(duck_hourly.index, duck_hourly["Total"],   "o-",  color="#FF6F00", lw=2.5, label="Total Load")
ax.plot(duck_hourly.index, duck_hourly["NetLoad"], "s-",  color="#1565C0", lw=2.5, label="Net Load (Load − Solar − Wind)")
ax.fill_between(duck_hourly.index, duck_hourly["Total"], duck_hourly["NetLoad"],
                alpha=0.15, color="#FFD700", label="Solar + Wind Generation")
ax.set_xlabel("Hour of Day")
ax.set_ylabel("Generation / Load (MW)")
ax.set_title(f"CAISO Duck Curve — {duck_day} (Spring Weekday)", fontsize=14, fontweight="bold")
ax.set_xticks(range(0, 24))
ax.set_xticklabels([f"{h:02d}:00" for h in range(24)], rotation=45, ha="right", fontsize=7)
ax.legend()
ax.grid(axis="y", alpha=0.3)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))

# Annotate ramp
ramp_start = duck_hourly["NetLoad"].idxmin()
ramp_end   = duck_hourly["NetLoad"].iloc[17:22].idxmax()
ax.annotate("Evening ramp\n(duck's neck)", xy=(ramp_end, duck_hourly.loc[ramp_end, "NetLoad"]),
            xytext=(ramp_end - 2, duck_hourly.loc[ramp_end, "NetLoad"] + 1500),
            arrowprops=dict(arrowstyle="->", color="red"), color="red", fontsize=9)
ax.annotate("Solar belly", xy=(ramp_start, duck_hourly.loc[ramp_start, "NetLoad"]),
            xytext=(ramp_start + 1, duck_hourly.loc[ramp_start, "NetLoad"] - 2000),
            arrowprops=dict(arrowstyle="->", color="navy"), color="navy", fontsize=9)
plt.tight_layout()
savefig("03_duck_curve")

duck_ramp = duck_hourly["NetLoad"].iloc[17:22].max() - duck_hourly["NetLoad"].min()
print(f"  Duck curve date: {duck_day}")
print(f"  Min net load: {duck_hourly['NetLoad'].min():,.0f} MW at hour {duck_hourly['NetLoad'].idxmin()}")
print(f"  Evening ramp magnitude: {duck_ramp:,.0f} MW")

# ── 5. Solar daily pattern (area chart) ───────────────────────────────────────
print("\n[4] Solar daily pattern …")
hourly_solar = fm.groupby("Hour")["Solar"].mean()

fig, ax = plt.subplots(figsize=(12, 6))
ax.fill_between(hourly_solar.index, hourly_solar.values, alpha=0.5, color="#FFD700")
ax.plot(hourly_solar.index, hourly_solar.values, color="#E65100", lw=2)
ax.set_xlabel("Hour of Day")
ax.set_ylabel("Average Solar Output (MW)")
ax.set_title("CAISO Average Solar Generation by Hour of Day", fontsize=14, fontweight="bold")
ax.set_xticks(range(0, 24))
ax.set_xticklabels([f"{h:02d}:00" for h in range(24)], rotation=45, ha="right", fontsize=7)
ax.grid(axis="y", alpha=0.3)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1000:.1f}k"))
peak_h = hourly_solar.idxmax()
ax.annotate(f"Peak: {hourly_solar.max():,.0f} MW\n@ {peak_h}:00",
            xy=(peak_h, hourly_solar.max()),
            xytext=(peak_h + 1.5, hourly_solar.max() * 0.92),
            arrowprops=dict(arrowstyle="->"), fontsize=9)
plt.tight_layout()
savefig("04_solar_daily_pattern")

print(f"  Solar peak hour: {peak_h}:00  avg {hourly_solar.max():,.0f} MW")

# ── 6. Wind vs Solar monthly comparison ───────────────────────────────────────
print("\n[5] Wind vs Solar monthly comparison …")
monthly_gen = fm.groupby("Month")[["Solar", "Wind"]].sum() / 1e6  # TWh

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(monthly_gen))
w = 0.38
ax.bar(x - w/2, monthly_gen["Solar"], w, label="Solar", color="#FFD700", edgecolor="white")
ax.bar(x + w/2, monthly_gen["Wind"],  w, label="Wind",  color="#4FC3F7", edgecolor="white")
ax.set_xticks(x)
ax.set_xticklabels([str(m) for m in monthly_gen.index], rotation=45, ha="right", fontsize=8)
ax.set_ylabel("Total Generation (TWh)")
ax.set_title("CAISO Monthly Solar vs Wind Generation", fontsize=14, fontweight="bold")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
savefig("05_wind_vs_solar_monthly")

print(f"  Solar total: {monthly_gen['Solar'].sum():.2f} TWh over dataset")
print(f"  Wind  total: {monthly_gen['Wind'].sum():.2f} TWh over dataset")

# ── 7. Curtailment proxy ───────────────────────────────────────────────────────
print("\n[6] Curtailment proxy …")
fm["SolarShare"] = fm["Solar"].clip(lower=0) / fm["Total"].replace(0, np.nan) * 100
curt_hours = fm[fm["SolarShare"] > 50].copy()
curt_by_month = curt_hours.groupby("Month").size()
total_by_month = fm.groupby("Month").size()
curt_pct = (curt_by_month / total_by_month * 100).fillna(0)

fig, ax = plt.subplots(figsize=(12, 6))
x = range(len(curt_pct))
ax.bar(x, curt_pct.values, color="#EF5350", alpha=0.8, edgecolor="white")
ax.set_xticks(x)
ax.set_xticklabels([str(m) for m in curt_pct.index], rotation=45, ha="right", fontsize=8)
ax.set_ylabel("% of Intervals with Solar > 50% of Total Load")
ax.set_title("CAISO Curtailment Proxy — Solar Oversupply Risk", fontsize=14, fontweight="bold")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
savefig("06_curtailment_proxy")

print(f"  Intervals with solar > 50%: {len(curt_hours):,} ({len(curt_hours)/len(fm)*100:.1f}%)")
if not curt_pct.empty:
    print(f"  Highest risk month: {curt_pct.idxmax()} ({curt_pct.max():.1f}%)")

# ── 8. Battery storage patterns ───────────────────────────────────────────────
print("\n[7] Battery storage patterns …")
st["Hour"] = st["Time"].dt.hour
# Positive Supply = discharging, negative (from Batteries columns) = charging
# Stand-alone and Hybrid can be +/- indicating charge/discharge
st["Total_Storage"] = st["Stand-alone Batteries"] + st["Hybrid Batteries"]

hourly_stor = st.groupby("Hour")[["Stand-alone Batteries", "Hybrid Batteries", "Total_Storage"]].mean()

fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(hourly_stor.index, hourly_stor["Stand-alone Batteries"],
       label="Stand-alone Batteries", color="#66BB6A", alpha=0.8, edgecolor="white")
ax.bar(hourly_stor.index, hourly_stor["Hybrid Batteries"],
       bottom=hourly_stor["Stand-alone Batteries"].clip(lower=0),
       label="Hybrid Batteries", color="#26A69A", alpha=0.8, edgecolor="white")
ax.axhline(0, color="black", lw=0.8, ls="--")
ax.set_xlabel("Hour of Day")
ax.set_ylabel("Average Net Output (MW)\n(positive = discharging, negative = charging)")
ax.set_title("CAISO Battery Storage: Average Charge/Discharge by Hour", fontsize=14, fontweight="bold")
ax.set_xticks(range(0, 24))
ax.set_xticklabels([f"{h:02d}:00" for h in range(24)], rotation=45, ha="right", fontsize=7)
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
savefig("07_battery_storage_pattern")

peak_discharge = hourly_stor["Total_Storage"].idxmax()
peak_charge    = hourly_stor["Total_Storage"].idxmin()
print(f"  Peak discharge hour: {peak_discharge}:00  ({hourly_stor['Total_Storage'].max():,.0f} MW avg)")
print(f"  Peak charge hour:    {peak_charge}:00  ({hourly_stor['Total_Storage'].min():,.0f} MW avg)")

# ── 9. Fuel mix evolution (stacked area) ──────────────────────────────────────
print("\n[8] Fuel mix evolution (stacked area) …")
monthly_share = monthly[FUEL_TYPES].div(monthly["Total"], axis=0) * 100
monthly_share.columns = FUEL_TYPES

stack_order = ["Coal", "Nuclear", "Natural Gas", "Large Hydro", "Geothermal",
               "Biomass", "Biogas", "Small Hydro", "Wind", "Solar",
               "Batteries", "Imports", "Other"]
stack_order = [f for f in stack_order if f in monthly_share.columns]

fig, ax = plt.subplots(figsize=(14, 7))
x = range(len(monthly_share))
bottom = np.zeros(len(monthly_share))
for fuel in stack_order:
    vals = monthly_share[fuel].values.clip(min=0)
    ax.bar(x, vals, bottom=bottom, label=fuel,
           color=FUEL_COLORS.get(fuel, "#999"), edgecolor="none", width=0.85)
    bottom += vals

ax.set_xticks(x)
ax.set_xticklabels([str(m) for m in monthly_share.index], rotation=45, ha="right", fontsize=8)
ax.set_ylabel("Share of Total Generation (%)")
ax.set_title("CAISO Fuel Mix Evolution — Monthly Generation Share", fontsize=14, fontweight="bold")
ax.yaxis.set_major_formatter(mticker.PercentFormatter())
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, ncol=1)
ax.grid(axis="y", alpha=0.2)
plt.tight_layout()
savefig("08_fuel_mix_evolution")

print("\n  Fuel mix first month vs last month:")
first = monthly_share.iloc[0]
last  = monthly_share.iloc[-1]
for fuel in ["Solar", "Wind", "Natural Gas", "Coal", "Nuclear"]:
    if fuel in monthly_share.columns:
        print(f"    {fuel:15s}: {first[fuel]:.1f}% → {last[fuel]:.1f}%  (Δ{last[fuel]-first[fuel]:+.1f}%)")

print("\nAll figures saved to:", FIG_DIR)
print("Done.")
