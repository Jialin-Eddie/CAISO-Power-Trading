"""Augment Experiment: Raw features + genuinely NEW derived features.

Key insight from prior experiments:
- Arm 1 (raw 32 features) RMSE=1.057 — baseline, hard to beat
- Feature Factory (derived only, no raw) RMSE=1.661 — worse (info loss)
- Arm 2 (raw + 3 redundant derived) RMSE=1.100 — no improvement

This experiment tests: raw features + derived features that encode
NONLINEAR transforms, THRESHOLDS, and REGIME info that tree models
can't easily discover from raw features alone.

Arm 1: Baseline (raw 32 features)
Arm 8: Augmented (raw 32 + ~10 genuinely new derived features)
"""
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

LEAKY_COLS = ["Load", "Solar", "Wind", "NatGas", "Batteries", "Net_Load", "hour_x_solar"]

PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": 8,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "verbose": -1,
    "n_jobs": -1,
}

WF_START = pd.Timestamp("2025-10-01", tz="UTC")
RETRAIN_FREQ_DAYS = 7
FORECAST_HORIZON = 24
STRUCTURAL_BREAK = pd.Timestamp("2024-09-06", tz="UTC")


def fit_seasonal_fourier(train_df):
    local_hour = train_df.index.tz_convert("America/Los_Angeles").hour.values.astype(float)
    s24 = np.sin(2 * np.pi * local_hour / 24)
    c24 = np.cos(2 * np.pi * local_hour / 24)
    s12 = np.sin(2 * np.pi * local_hour / 12)
    c12 = np.cos(2 * np.pi * local_hour / 12)
    s8  = np.sin(2 * np.pi * local_hour / 8)
    c8  = np.cos(2 * np.pi * local_hour / 8)
    X = np.column_stack([s24, c24, s12, c12, s8, c8, np.ones(len(local_hour))])
    y = train_df["LMP"].values
    mask = ~np.isnan(y)
    coeffs, _, _, _ = np.linalg.lstsq(X[mask], y[mask], rcond=None)
    return coeffs


def predict_seasonal_fourier(index, coeffs):
    local_hour = index.tz_convert("America/Los_Angeles").hour.values.astype(float)
    s24 = np.sin(2 * np.pi * local_hour / 24)
    c24 = np.cos(2 * np.pi * local_hour / 24)
    s12 = np.sin(2 * np.pi * local_hour / 12)
    c12 = np.cos(2 * np.pi * local_hour / 12)
    s8  = np.sin(2 * np.pi * local_hour / 8)
    c8  = np.cos(2 * np.pi * local_hour / 8)
    X = np.column_stack([s24, c24, s12, c12, s8, c8, np.ones(len(local_hour))])
    return X @ coeffs


def build_augment_features(df_slice, seasonal_pred, train_nl_percentiles, train_lmp_std):
    """Build GENUINELY NEW features that raw features don't contain.

    These encode nonlinear transforms, thresholds, and regime info
    that LightGBM would need many splits to discover from raw features.

    Does NOT duplicate raw features — only adds new information dimensions.
    """
    feat = pd.DataFrame(index=df_slice.index)
    local = df_slice.index.tz_convert("America/Los_Angeles")

    # ── 1. Anomaly signals: deviation from seasonal norm ──
    # Raw features have LMP_lag1 (absolute). This adds: "how unusual is it?"
    if "LMP_lag1" in df_slice.columns:
        shifted_1 = df_slice.index - pd.Timedelta(hours=1)
        seas_lag1 = predict_seasonal_fourier(shifted_1, seasonal_pred) if callable(seasonal_pred) else np.zeros(len(df_slice))
        feat["deviation_lag1"] = df_slice["LMP_lag1"].values - seas_lag1
    if "LMP_lag24" in df_slice.columns:
        shifted_24 = df_slice.index - pd.Timedelta(hours=24)
        seas_lag24 = predict_seasonal_fourier(shifted_24, seasonal_pred) if callable(seasonal_pred) else np.zeros(len(df_slice))
        feat["deviation_lag24"] = df_slice["LMP_lag24"].values - seas_lag24

    # ── 2. Supply curve position (nonlinear transform of Net_Load) ──
    # Raw features have Net_Load_lag1 (linear). This adds: where on the merit order?
    if "Net_Load_lag1" in df_slice.columns:
        nl = df_slice["Net_Load_lag1"].values
        nl_p25, nl_p50, nl_p75, nl_p90 = train_nl_percentiles
        # Normalized position [0, 1]
        nl_range = nl_p90 - nl_p25
        if nl_range > 0:
            feat["supply_curve_position"] = np.clip((nl - nl_p25) / nl_range, 0, 1)
        else:
            feat["supply_curve_position"] = 0.5
        # Binary thresholds — tree models need many splits to discover these
        feat["peaker_zone"] = (nl > nl_p75).astype(float)
        feat["scarcity_zone"] = (nl > nl_p90).astype(float)
        feat["oversupply_zone"] = (nl < nl_p25).astype(float)

    # ── 3. Volatility regime (not directly in raw features) ──
    if "LMP_roll24_std" in df_slice.columns and train_lmp_std > 0:
        feat["vol_ratio"] = df_slice["LMP_roll24_std"].values / train_lmp_std
        feat["high_vol_regime"] = (feat["vol_ratio"] > 1.5).astype(float)
        feat["low_vol_regime"] = (feat["vol_ratio"] < 0.5).astype(float)

    # ── 4. Market regime indicators (domain knowledge, not discoverable from raw) ──
    pt_hour = local.hour
    feat["regime_solar_peak"] = ((pt_hour >= 10) & (pt_hour <= 15)).astype(float)
    feat["regime_evening_ramp"] = ((pt_hour >= 16) & (pt_hour <= 20)).astype(float)
    feat["regime_night"] = ((pt_hour >= 21) | (pt_hour <= 6)).astype(float)
    feat["regime_morning"] = ((pt_hour >= 7) & (pt_hour <= 9)).astype(float)

    # ── 5. Spike risk proxy ──
    # Combines multiple raw features into a single risk signal
    if "LMP_zscore" in df_slice.columns and "neg_price_24h_count" in df_slice.columns:
        zscore = df_slice["LMP_zscore"].fillna(0).values
        neg_count = df_slice["neg_price_24h_count"].fillna(0).values
        feat["spike_risk"] = np.abs(zscore) + neg_count * 0.5

    # ── 6. Price momentum strength (nonlinear) ──
    if "LMP_diff1" in df_slice.columns and "LMP_roll24_std" in df_slice.columns:
        std = df_slice["LMP_roll24_std"].replace(0, np.nan).values
        feat["momentum_zscore"] = df_slice["LMP_diff1"].values / std

    # ── 7. Structural break indicator ──
    feat["post_break"] = (df_slice.index >= STRUCTURAL_BREAK).astype(float)

    return feat


def train_lgbm(X_train, y_train, params=None):
    if params is None:
        params = PARAMS
    val_split = int(len(X_train) * 0.9)
    X_tr, y_tr = X_train.iloc[:val_split], y_train.iloc[:val_split]
    X_vl, y_vl = X_train.iloc[val_split:], y_train.iloc[val_split:]
    dtrain = lgb.Dataset(X_tr, y_tr)
    dval = lgb.Dataset(X_vl, y_vl, reference=dtrain)
    model = lgb.train(
        params, dtrain,
        num_boost_round=1000,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    return model


def dm_test(e1, e2, h=1):
    e1, e2 = np.array(e1), np.array(e2)
    mask = ~(np.isnan(e1) | np.isnan(e2))
    e1, e2 = e1[mask], e2[mask]
    d = e1**2 - e2**2
    n = len(d)
    if n < 10:
        return np.nan, np.nan
    d_bar = np.mean(d)
    gamma_0 = np.var(d, ddof=0)
    var_d = gamma_0 / n
    if var_d <= 0:
        return np.nan, np.nan
    dm_stat = d_bar / np.sqrt(var_d)
    hln_correction = np.sqrt((n + 1 - 2*h + h*(h-1)/n) / n)
    dm_stat_corrected = dm_stat * hln_correction
    p_val = 2 * (1 - stats.t.cdf(abs(dm_stat_corrected), df=n-1))
    return dm_stat_corrected, p_val


# =========================================================================
# Main
# =========================================================================
print("=" * 70)
print("Augment Experiment: Raw + Genuinely New Derived Features")
print("=" * 70)

df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "features.parquet")
WF_END = df.index.max()
FEATURE_COLS_BASE = [c for c in df.columns if c not in ["LMP", "is_spike"] + LEAKY_COLS]

print(f"Data: {df.index.min().date()} to {WF_END.date()} ({len(df)} hours)")
print(f"WF: {WF_START.date()} to {WF_END.date()}")
print(f"Base features: {len(FEATURE_COLS_BASE)}")

ARM_NAMES = ["Arm1_Baseline", "Arm8_Augmented"]
results = {arm: {"times": [], "actuals": [], "preds": [], "is_spike": []} for arm in ARM_NAMES}
feat_importance = {arm: {} for arm in ARM_NAMES}
augment_feature_names = None

current = WF_START
iteration = 0

while current < WF_END:
    forecast_end = min(current + pd.Timedelta(hours=FORECAST_HORIZON), WF_END)
    train_df = df[df.index < current].copy()
    test_df = df[(df.index >= current) & (df.index < forecast_end)].copy()

    if len(test_df) == 0 or len(train_df) < 168:
        current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
        continue

    train_lmp_std = train_df["LMP"].std()

    # Fit seasonal on train-only (for deviation features)
    seasonal_coeffs = fit_seasonal_fourier(train_df)

    # Compute Net_Load percentiles from train data (for supply curve features)
    nl_col = "Net_Load_lag1"
    if nl_col in train_df.columns:
        nl_vals = train_df[nl_col].dropna().values
        train_nl_percentiles = (
            np.percentile(nl_vals, 25),
            np.percentile(nl_vals, 50),
            np.percentile(nl_vals, 75),
            np.percentile(nl_vals, 90),
        )
    else:
        train_nl_percentiles = (0, 0, 0, 0)

    # ── ARM 1: Baseline ──
    X_train_a1 = train_df[FEATURE_COLS_BASE].fillna(-999)
    y_train = train_df["LMP"]
    X_test_a1 = test_df[FEATURE_COLS_BASE].fillna(-999)

    model_a1 = train_lgbm(X_train_a1, y_train)
    pred_a1 = model_a1.predict(X_test_a1)

    for col, imp in zip(FEATURE_COLS_BASE, model_a1.feature_importance(importance_type="gain")):
        feat_importance["Arm1_Baseline"][col] = feat_importance["Arm1_Baseline"].get(col, 0) + imp

    # ── ARM 8: Augmented (raw + derived) ──
    aug_train = build_augment_features(train_df, seasonal_coeffs, train_nl_percentiles, train_lmp_std)
    aug_test = build_augment_features(test_df, seasonal_coeffs, train_nl_percentiles, train_lmp_std)

    X_train_a8 = pd.concat([train_df[FEATURE_COLS_BASE], aug_train], axis=1).fillna(-999)
    X_test_a8 = pd.concat([test_df[FEATURE_COLS_BASE], aug_test], axis=1).fillna(-999)

    if augment_feature_names is None:
        augment_feature_names = list(aug_train.columns)
        print(f"\nNew derived features ({len(augment_feature_names)}):")
        for i, c in enumerate(augment_feature_names):
            print(f"  [{i:2d}] {c}")
        print(f"\nTotal features: {len(FEATURE_COLS_BASE)} base + {len(augment_feature_names)} new = {len(X_train_a8.columns)}")
        print()

    model_a8 = train_lgbm(X_train_a8, y_train)
    pred_a8 = model_a8.predict(X_test_a8)

    all_cols_a8 = list(X_train_a8.columns)
    for col, imp in zip(all_cols_a8, model_a8.feature_importance(importance_type="gain")):
        feat_importance["Arm8_Augmented"][col] = feat_importance["Arm8_Augmented"].get(col, 0) + imp

    # ── Collect ──
    actuals = test_df["LMP"].values
    is_spike = test_df["is_spike"].values if "is_spike" in test_df.columns else np.zeros(len(test_df))
    times = list(test_df.index)

    for arm, preds in zip(ARM_NAMES, [pred_a1, pred_a8]):
        results[arm]["times"].extend(times)
        results[arm]["actuals"].extend(actuals.tolist())
        results[arm]["preds"].extend(preds.tolist())
        results[arm]["is_spike"].extend(is_spike.tolist())

    if iteration % 5 == 0:
        r1 = np.sqrt(np.mean((np.array(results["Arm1_Baseline"]["actuals"]) - np.array(results["Arm1_Baseline"]["preds"]))**2))
        r8 = np.sqrt(np.mean((np.array(results["Arm8_Augmented"]["actuals"]) - np.array(results["Arm8_Augmented"]["preds"]))**2))
        print(f"  [{iteration:3d}] {current.date()} | Arm1={r1:.3f} | Arm8={r8:.3f} | delta={r8-r1:+.4f}")

    current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
    iteration += 1

# =========================================================================
# Evaluation
# =========================================================================
print("\n" + "=" * 70)
print("RESULTS")
print("=" * 70)

metrics = {}
for arm in ARM_NAMES:
    a = np.array(results[arm]["actuals"])
    p = np.array(results[arm]["preds"])
    rmse = np.sqrt(mean_squared_error(a, p))
    mae = mean_absolute_error(a, p)
    non_zero = a != 0
    mape = np.mean(np.abs((a[non_zero] - p[non_zero]) / a[non_zero])) * 100
    diff_a, diff_p = np.diff(a), np.diff(p)
    direction = np.mean(np.sign(diff_a) == np.sign(diff_p)) * 100
    metrics[arm] = {"RMSE": rmse, "MAE": mae, "MAPE": mape, "Dir%": direction, "N": len(a)}

print(f"\n{'Arm':<25s} | {'RMSE':>7s} | {'MAE':>7s} | {'MAPE%':>7s} | {'Dir%':>6s}")
print("-" * 65)
for arm in ARM_NAMES:
    m = metrics[arm]
    print(f"{arm:<25s} | {m['RMSE']:7.3f} | {m['MAE']:7.3f} | {m['MAPE']:6.1f}% | {m['Dir%']:5.1f}%")

# DM test
e1 = np.array(results["Arm1_Baseline"]["actuals"]) - np.array(results["Arm1_Baseline"]["preds"])
e8 = np.array(results["Arm8_Augmented"]["actuals"]) - np.array(results["Arm8_Augmented"]["preds"])
dm_stat, p_val = dm_test(e1, e8)
better = "Arm8 BETTER" if dm_stat > 0 else "Arm8 WORSE"
sig = "***" if p_val < 0.01 else "**" if p_val < 0.05 else "*" if p_val < 0.10 else "n.s."
print(f"\nDiebold-Mariano: DM={dm_stat:+.3f}, p={p_val:.4f} {sig} ({better})")

delta_rmse = metrics["Arm8_Augmented"]["RMSE"] - metrics["Arm1_Baseline"]["RMSE"]
pct = delta_rmse / metrics["Arm1_Baseline"]["RMSE"] * 100
print(f"RMSE change: {delta_rmse:+.4f} ({pct:+.2f}%)")

# Feature importance: which NEW features matter?
print("\n--- Arm 8 Feature Importance: NEW derived features ---")
fi_a8 = feat_importance["Arm8_Augmented"]
total_imp = sum(fi_a8.values()) or 1
new_features_imp = {k: v for k, v in fi_a8.items() if k in augment_feature_names}
old_features_imp = {k: v for k, v in fi_a8.items() if k not in augment_feature_names}

new_total = sum(new_features_imp.values())
old_total = sum(old_features_imp.values())
print(f"\n  Original features:  {old_total/total_imp*100:.1f}% of total importance")
print(f"  New derived features: {new_total/total_imp*100:.1f}% of total importance")

print(f"\n  Top new features:")
for feat_name, imp in sorted(new_features_imp.items(), key=lambda x: x[1], reverse=True)[:10]:
    print(f"    {feat_name:<30s} {imp/total_imp*100:5.2f}%")

print(f"\n  Top original features (Arm 8):")
for feat_name, imp in sorted(old_features_imp.items(), key=lambda x: x[1], reverse=True)[:10]:
    print(f"    {feat_name:<30s} {imp/total_imp*100:5.2f}%")

# Regime RMSE
print("\n--- RMSE by Regime ---")
for arm in ARM_NAMES:
    a = np.array(results[arm]["actuals"])
    p = np.array(results[arm]["preds"])
    t = pd.DatetimeIndex(results[arm]["times"]).tz_convert("America/Los_Angeles")
    h = t.hour
    regimes = {
        "Solar(10-15)": (h >= 10) & (h <= 15),
        "EveRamp(16-20)": (h >= 16) & (h <= 20),
        "Night(21-06)": (h >= 21) | (h <= 6),
        "Morning(07-09)": (h >= 7) & (h <= 9),
    }
    parts = []
    for rname, rmask in regimes.items():
        if rmask.sum() > 0:
            r = np.sqrt(np.mean((a[rmask] - p[rmask])**2))
            parts.append(f"{rname}={r:.3f}")
    print(f"  {arm}: {' | '.join(parts)}")

# =========================================================================
# Save
# =========================================================================
OUT = PROJECT_ROOT / "output"
FIG = OUT / "figures"

# Figure: side by side importance
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

ax = axes[0]
fi_a1 = feat_importance["Arm1_Baseline"]
total_a1 = sum(fi_a1.values()) or 1
sorted_a1 = sorted(fi_a1.items(), key=lambda x: x[1], reverse=True)[:15]
names_a1 = [n for n, _ in sorted_a1]
vals_a1 = [v/total_a1*100 for _, v in sorted_a1]
ax.barh(names_a1[::-1], vals_a1[::-1], color="steelblue", alpha=0.8)
ax.set_xlabel("Importance (%)")
ax.set_title("Arm 1 (Baseline) — Top 15")
ax.grid(axis="x", alpha=0.3)

ax = axes[1]
sorted_a8 = sorted(fi_a8.items(), key=lambda x: x[1], reverse=True)[:15]
names_a8 = [n for n, _ in sorted_a8]
vals_a8 = [v/total_imp*100 for _, v in sorted_a8]
colors_a8 = ["coral" if n in augment_feature_names else "steelblue" for n in names_a8]
ax.barh(names_a8[::-1], vals_a8[::-1], color=colors_a8[::-1], alpha=0.8)
ax.set_xlabel("Importance (%)")
ax.set_title("Arm 8 (Augmented) — Top 15 (red=new)")
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig(FIG / "exp_augment_importance.png", dpi=150)
plt.close()

# Figure: RMSE comparison bar
fig, ax = plt.subplots(figsize=(8, 5))
arms_short = ["Arm1\nBaseline\n(32 feat)", "Arm8\nAugmented\n(32+new)"]
rmses = [metrics[a]["RMSE"] for a in ARM_NAMES]
colors = ["steelblue", "coral"]
bars = ax.bar(arms_short, rmses, color=colors, edgecolor="k", linewidth=0.5)
for bar, val in zip(bars, rmses):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f"{val:.3f}",
            ha="center", va="bottom", fontsize=13, fontweight="bold")
ax.set_ylabel("RMSE ($/MWh)")
ax.set_title(f"Augment Experiment: RMSE Change = {delta_rmse:+.4f} ({pct:+.2f}%)")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "exp_augment_rmse.png", dpi=150)
plt.close()

# Report
m1, m8 = metrics["Arm1_Baseline"], metrics["Arm8_Augmented"]
report = f"""# Augment Experiment Results

> Date: 2026-04-07 | OOS: {WF_START.date()} ~ {WF_END.date()} | {iteration} WF windows | {m1['N']} hours

## Question
Does augmenting raw features with genuinely new derived features
(nonlinear transforms, thresholds, regime indicators) improve over baseline?

## Results

| Arm | RMSE | MAE | MAPE% | Dir% |
|-----|------|-----|-------|------|
| Arm 1 (Baseline, 32 feat) | {m1['RMSE']:.3f} | {m1['MAE']:.3f} | {m1['MAPE']:.1f} | {m1['Dir%']:.1f} |
| Arm 8 (Augmented, 32+{len(augment_feature_names)}) | {m8['RMSE']:.3f} | {m8['MAE']:.3f} | {m8['MAPE']:.1f} | {m8['Dir%']:.1f} |

**RMSE change: {delta_rmse:+.4f} ({pct:+.2f}%)**
**DM test: stat={dm_stat:+.3f}, p={p_val:.4f} {sig}**

## New Derived Features Added ({len(augment_feature_names)} total)

| Category | Features | Information NOT in raw features |
|----------|----------|-------------------------------|
| Anomaly signal | deviation_lag1, deviation_lag24 | How unusual is recent price vs seasonal norm |
| Supply curve | supply_curve_position, peaker/scarcity/oversupply_zone | Nonlinear merit order position + binary thresholds |
| Volatility regime | vol_ratio, high/low_vol_regime | Discrete regime states |
| Market regime | regime_solar_peak/evening_ramp/night/morning | Domain-driven market state |
| Spike risk | spike_risk | Composite risk signal |
| Momentum | momentum_zscore | Vol-normalized price change |
| Structural | post_break | Pre/post 2024-09-06 regime |

## Feature Importance Split (Arm 8)

- Original features: {old_total/total_imp*100:.1f}% of total importance
- New derived features: {new_total/total_imp*100:.1f}% of total importance

## Interpretation

{'The augmented features provide meaningful improvement — domain knowledge adds value beyond what LightGBM can discover from raw features alone.' if m8['RMSE'] < m1['RMSE'] and p_val < 0.05 else 'The augmented features do not significantly improve over the baseline, confirming that LightGBM already efficiently extracts the relevant signal from raw features.' if abs(delta_rmse) < 0.05 else 'Mixed result — the RMSE change is small and may not be practically significant.'}
"""

report_path = OUT / "experiment_augment_results.md"
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report)

print(f"\nReport: {report_path}")
print(f"Figures: {FIG}/exp_augment_*.png")
print("\n[DONE]")
