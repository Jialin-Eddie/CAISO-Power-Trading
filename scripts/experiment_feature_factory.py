"""Feature Factory Experiment: Representation Learning for LMP Forecasting.

Core idea: Stage 1 builds specialized models that REPLACE raw features with
domain-informed representations. Stage 2 sees ONLY derived features.

Arm 1: Baseline (same as experiment_5arm.py Arm 1) — raw features → LightGBM → LMP
Arm 6: Feature Factory — Stage 1 generates derived features → ONLY derived → LightGBM → LMP
Arm 7: Feature Factory + hourly median seasonal (more precise Stage 1)

Key principle: Stage 2 does NOT see original features. No shortcuts.

Critical rules (from .claude/rules/):
  - Seasonal/fundamental fitted on train-only per WF window (no look-ahead)
  - All lag features must be valid at DAM bid time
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


def fit_hourly_median_seasonal(train_df):
    """Fit hourly median profile from train data. More precise than Fourier."""
    local = train_df.index.tz_convert("America/Los_Angeles")
    train_copy = train_df[["LMP"]].copy()
    train_copy["pt_hour"] = local.hour
    train_copy["is_weekend"] = (local.dayofweek >= 5).astype(int)
    train_copy["month"] = local.month
    hourly_profile = train_copy.groupby("pt_hour")["LMP"].median()
    weekend_adj = train_copy.groupby("is_weekend")["LMP"].median()
    weekend_delta = weekend_adj.get(1, weekend_adj.get(0, 0)) - weekend_adj.get(0, weekend_adj.get(1, 0))
    monthly_profile = train_copy.groupby("month")["LMP"].median()
    overall_median = train_copy["LMP"].median()
    monthly_adj = monthly_profile - overall_median
    return hourly_profile, weekend_delta, monthly_adj, overall_median


def predict_hourly_median_seasonal(index, hourly_profile, weekend_delta, monthly_adj, overall_median):
    """Apply hourly median seasonal profile to a datetime index."""
    local = index.tz_convert("America/Los_Angeles")
    pt_hour = local.hour
    is_weekend = (local.dayofweek >= 5).astype(int)
    month = local.month
    pred = np.array([hourly_profile.get(h, overall_median) for h in pt_hour])
    pred = pred + np.array([weekend_delta * w for w in is_weekend])
    pred = pred + np.array([monthly_adj.get(m, 0) for m in month])
    return pred


def fit_fundamental_ols(train_df, seasonal_pred_train):
    """Fit OLS on deseasoned LMP. Post-break only."""
    train_df = train_df.copy()
    train_df["lmp_deseasoned"] = train_df["LMP"] - seasonal_pred_train
    regressors = ["Net_Load_lag1", "Solar_lag1", "Load_lag1"]
    available_regs = [r for r in regressors if r in train_df.columns]
    post_mask = train_df.index >= STRUCTURAL_BREAK
    subset = train_df[post_mask] if post_mask.sum() > 50 else train_df
    y = subset["lmp_deseasoned"].values
    cols = [c for c in available_regs if c in subset.columns]
    if not cols:
        return np.zeros(1), ["intercept"]
    X_parts = [subset[c].values for c in cols] + [np.ones(len(subset))]
    X = np.column_stack(X_parts)
    mask = ~(np.isnan(y) | np.any(np.isnan(X), axis=1))
    if mask.sum() < 10:
        return np.zeros(len(cols) + 1), cols + ["intercept"]
    coeffs, _, _, _ = np.linalg.lstsq(X[mask], y[mask], rcond=None)
    return coeffs, cols + ["intercept"]


def predict_fundamental(df_slice, coeffs, col_names):
    reg_cols = [c for c in col_names if c != "intercept"]
    parts = []
    for c in reg_cols:
        if c in df_slice.columns:
            parts.append(df_slice[c].fillna(0).values)
        else:
            parts.append(np.zeros(len(df_slice)))
    parts.append(np.ones(len(df_slice)))
    X = np.column_stack(parts)
    return X @ coeffs


def build_feature_factory(df_slice, seasonal_pred, fundamental_pred, seasonal_coeffs,
                          fund_coeffs, fund_col_names, train_lmp_std):
    """Build the COMPLETE derived feature set that REPLACES original features.

    Returns a DataFrame with ONLY derived features. No original features pass through.

    Feature categories:
    1. Seasonal intelligence: seasonal_pred, deviation_from_seasonal
    2. Fundamental intelligence: fundamental_pred, supply_curve_position
    3. Residual dynamics: residual_lag1/24/168, residual_roll24_mean/std
    4. Volatility regime: ewma_vol, vol_ratio
    5. Price regime: price_zscore, recent_trend
    6. Spike risk: spike_risk_proxy
    7. Regime context: regime indicators
    """
    feat = pd.DataFrame(index=df_slice.index)
    local = df_slice.index.tz_convert("America/Los_Angeles")
    lmp = df_slice["LMP"].values
    deterministic = seasonal_pred + fundamental_pred

    # ── 1. Seasonal intelligence ──
    feat["seasonal_pred"] = seasonal_pred
    feat["fundamental_pred"] = fundamental_pred
    feat["deterministic_pred"] = deterministic

    # Deviation from seasonal at lag positions (how unusual was recent price?)
    if "LMP_lag1" in df_slice.columns:
        shifted_1 = df_slice.index - pd.Timedelta(hours=1)
        seas_lag1 = predict_seasonal_fourier(shifted_1, seasonal_coeffs)
        feat["deviation_lag1"] = df_slice["LMP_lag1"].values - seas_lag1
    if "LMP_lag2" in df_slice.columns:
        shifted_2 = df_slice.index - pd.Timedelta(hours=2)
        seas_lag2 = predict_seasonal_fourier(shifted_2, seasonal_coeffs)
        feat["deviation_lag2"] = df_slice["LMP_lag2"].values - seas_lag2
    if "LMP_lag24" in df_slice.columns:
        shifted_24 = df_slice.index - pd.Timedelta(hours=24)
        seas_lag24 = predict_seasonal_fourier(shifted_24, seasonal_coeffs)
        feat["deviation_lag24"] = df_slice["LMP_lag24"].values - seas_lag24
    if "LMP_lag168" in df_slice.columns:
        shifted_168 = df_slice.index - pd.Timedelta(hours=168)
        seas_lag168 = predict_seasonal_fourier(shifted_168, seasonal_coeffs)
        feat["deviation_lag168"] = df_slice["LMP_lag168"].values - seas_lag168

    # ── 2. Fundamental intelligence ──
    # Supply curve position: where on the merit order is current net load?
    if "Net_Load_lag1" in df_slice.columns:
        nl = df_slice["Net_Load_lag1"].values
        nl_min, nl_max = np.nanmin(nl), np.nanmax(nl)
        if nl_max > nl_min:
            feat["supply_curve_position"] = (nl - nl_min) / (nl_max - nl_min)
        else:
            feat["supply_curve_position"] = 0.5
        # Nonlinear: is net load in the "peaker" zone? (above 75th percentile)
        nl_p75 = np.nanpercentile(nl, 75)
        feat["peaker_zone"] = (nl > nl_p75).astype(float)

    # Load surprise: deviation from what fundamental model expects
    if "Load_lag1" in df_slice.columns and "Load_lag24" in df_slice.columns:
        feat["load_change_24h"] = df_slice["Load_lag1"].values - df_slice["Load_lag24"].values

    # ── 3. Residual dynamics ──
    if "LMP_diff1" in df_slice.columns:
        feat["residual_diff1"] = df_slice["LMP_diff1"].values  # price momentum
    if "LMP_diff24" in df_slice.columns:
        feat["residual_diff24"] = df_slice["LMP_diff24"].values  # daily change

    # Rolling residual stats (deviation from seasonal rolling)
    if "LMP_roll24_mean" in df_slice.columns:
        feat["deviation_roll24_mean"] = df_slice["LMP_roll24_mean"].values - seasonal_pred
    if "LMP_roll24_std" in df_slice.columns:
        feat["ewma_vol"] = df_slice["LMP_roll24_std"].values

    if "LMP_roll168_mean" in df_slice.columns:
        feat["deviation_roll168_mean"] = df_slice["LMP_roll168_mean"].values - seasonal_pred

    # ── 4. Volatility regime ──
    if "LMP_roll24_std" in df_slice.columns and train_lmp_std > 0:
        feat["vol_ratio"] = df_slice["LMP_roll24_std"].values / train_lmp_std
        feat["vol_regime_high"] = (feat["vol_ratio"] > 1.5).astype(float)

    # ── 5. Price regime ──
    if "LMP_zscore" in df_slice.columns:
        feat["price_zscore"] = df_slice["LMP_zscore"].values

    # ── 6. Spike risk proxy ──
    if "neg_price_24h_count" in df_slice.columns:
        feat["neg_price_24h_count"] = df_slice["neg_price_24h_count"].values
    if "LMP_lag24_max" in df_slice.columns:
        feat["recent_max_deviation"] = df_slice["LMP_lag24_max"].values - seasonal_pred

    # ── 7. LMP component residuals ──
    if "Energy_lag1" in df_slice.columns:
        feat["energy_lag1"] = df_slice["Energy_lag1"].values
    if "Congestion_lag1" in df_slice.columns:
        feat["congestion_lag1"] = df_slice["Congestion_lag1"].values
    if "Loss_lag1" in df_slice.columns:
        feat["loss_lag1"] = df_slice["Loss_lag1"].values

    # ── 8. Regime indicators ──
    pt_hour = local.hour
    feat["regime_solar_peak"] = ((pt_hour >= 10) & (pt_hour <= 15)).astype(float)
    feat["regime_evening_ramp"] = ((pt_hour >= 16) & (pt_hour <= 20)).astype(float)
    feat["regime_night"] = ((pt_hour >= 21) | (pt_hour <= 6)).astype(float)
    feat["regime_morning"] = ((pt_hour >= 7) & (pt_hour <= 9)).astype(float)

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
print("Feature Factory Experiment")
print("=" * 70)

df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "features.parquet")
WF_END = df.index.max()
FEATURE_COLS_BASE = [c for c in df.columns if c not in ["LMP", "is_spike"] + LEAKY_COLS]

print(f"Data: {df.index.min().date()} to {WF_END.date()} ({len(df)} hours)")
print(f"WF: {WF_START.date()} to {WF_END.date()}")
print(f"Base features: {len(FEATURE_COLS_BASE)}")
print()

ARM_NAMES = ["Arm1_Baseline", "Arm6_FeatureFactory_Fourier", "Arm7_FeatureFactory_Median"]
results = {arm: {"times": [], "actuals": [], "preds": [], "is_spike": []} for arm in ARM_NAMES}
feat_importance = {arm: {} for arm in ARM_NAMES}
factory_feature_names = None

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

    # ── Fit seasonal + fundamental (train-only) ──
    seasonal_coeffs_fourier = fit_seasonal_fourier(train_df)
    seas_train_fourier = predict_seasonal_fourier(train_df.index, seasonal_coeffs_fourier)
    seas_test_fourier  = predict_seasonal_fourier(test_df.index, seasonal_coeffs_fourier)

    hourly_prof, wknd_delta, monthly_adj, overall_med = fit_hourly_median_seasonal(train_df)
    seas_train_median = predict_hourly_median_seasonal(train_df.index, hourly_prof, wknd_delta, monthly_adj, overall_med)
    seas_test_median  = predict_hourly_median_seasonal(test_df.index, hourly_prof, wknd_delta, monthly_adj, overall_med)

    fund_coeffs, fund_col_names = fit_fundamental_ols(train_df, seas_train_fourier)
    fund_train = predict_fundamental(train_df, fund_coeffs, fund_col_names)
    fund_test  = predict_fundamental(test_df, fund_coeffs, fund_col_names)

    fund_coeffs_med, fund_col_names_med = fit_fundamental_ols(train_df, seas_train_median)
    fund_train_med = predict_fundamental(train_df, fund_coeffs_med, fund_col_names_med)
    fund_test_med  = predict_fundamental(test_df, fund_coeffs_med, fund_col_names_med)

    # ── ARM 1: Baseline (raw features → LMP) ──
    X_train_a1 = train_df[FEATURE_COLS_BASE].fillna(-999)
    y_train_a1 = train_df["LMP"]
    X_test_a1  = test_df[FEATURE_COLS_BASE].fillna(-999)

    model_a1 = train_lgbm(X_train_a1, y_train_a1)
    pred_a1  = model_a1.predict(X_test_a1)

    for col, imp in zip(FEATURE_COLS_BASE, model_a1.feature_importance(importance_type="gain")):
        feat_importance["Arm1_Baseline"][col] = feat_importance["Arm1_Baseline"].get(col, 0) + imp

    # ── ARM 6: Feature Factory (Fourier seasonal) — ONLY derived features ──
    ff_train_6 = build_feature_factory(
        train_df, seas_train_fourier, fund_train,
        seasonal_coeffs_fourier, fund_coeffs, fund_col_names, train_lmp_std
    ).fillna(-999)
    ff_test_6 = build_feature_factory(
        test_df, seas_test_fourier, fund_test,
        seasonal_coeffs_fourier, fund_coeffs, fund_col_names, train_lmp_std
    ).fillna(-999)

    if factory_feature_names is None:
        factory_feature_names = list(ff_train_6.columns)
        print(f"Feature Factory features ({len(factory_feature_names)}):")
        for i, c in enumerate(factory_feature_names):
            print(f"  [{i:2d}] {c}")
        print()

    model_a6 = train_lgbm(ff_train_6, y_train_a1)
    pred_a6  = model_a6.predict(ff_test_6)

    for col, imp in zip(ff_train_6.columns, model_a6.feature_importance(importance_type="gain")):
        feat_importance["Arm6_FeatureFactory_Fourier"][col] = feat_importance["Arm6_FeatureFactory_Fourier"].get(col, 0) + imp

    # ── ARM 7: Feature Factory (hourly median seasonal) — more precise Stage 1 ──
    ff_train_7 = build_feature_factory(
        train_df, seas_train_median, fund_train_med,
        seasonal_coeffs_fourier, fund_coeffs_med, fund_col_names_med, train_lmp_std
    ).fillna(-999)
    ff_test_7 = build_feature_factory(
        test_df, seas_test_median, fund_test_med,
        seasonal_coeffs_fourier, fund_coeffs_med, fund_col_names_med, train_lmp_std
    ).fillna(-999)

    model_a7 = train_lgbm(ff_train_7, y_train_a1)
    pred_a7  = model_a7.predict(ff_test_7)

    for col, imp in zip(ff_train_7.columns, model_a7.feature_importance(importance_type="gain")):
        feat_importance["Arm7_FeatureFactory_Median"][col] = feat_importance["Arm7_FeatureFactory_Median"].get(col, 0) + imp

    # ── Collect results ──
    actuals = test_df["LMP"].values
    is_spike = test_df["is_spike"].values if "is_spike" in test_df.columns else np.zeros(len(test_df))
    times = list(test_df.index)

    for arm, preds in zip(ARM_NAMES, [pred_a1, pred_a6, pred_a7]):
        results[arm]["times"].extend(times)
        results[arm]["actuals"].extend(actuals.tolist())
        results[arm]["preds"].extend(preds.tolist())
        results[arm]["is_spike"].extend(is_spike.tolist())

    if iteration % 5 == 0:
        r1 = np.sqrt(np.mean((np.array(results["Arm1_Baseline"]["actuals"]) - np.array(results["Arm1_Baseline"]["preds"]))**2))
        r6 = np.sqrt(np.mean((np.array(results["Arm6_FeatureFactory_Fourier"]["actuals"]) - np.array(results["Arm6_FeatureFactory_Fourier"]["preds"]))**2))
        r7 = np.sqrt(np.mean((np.array(results["Arm7_FeatureFactory_Median"]["actuals"]) - np.array(results["Arm7_FeatureFactory_Median"]["preds"]))**2))
        print(f"  [{iteration:3d}] {current.date()} | A1={r1:.3f} | A6_Fourier={r6:.3f} | A7_Median={r7:.3f}")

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
    s = np.array(results[arm]["is_spike"])
    rmse = np.sqrt(mean_squared_error(a, p))
    mae = mean_absolute_error(a, p)
    non_zero = a != 0
    mape = np.mean(np.abs((a[non_zero] - p[non_zero]) / a[non_zero])) * 100
    diff_a, diff_p = np.diff(a), np.diff(p)
    direction = np.mean(np.sign(diff_a) == np.sign(diff_p)) * 100
    spike_mask = s == 1
    base_mask = s == 0
    rmse_base = np.sqrt(np.mean((a[base_mask] - p[base_mask])**2)) if base_mask.sum() > 0 else np.nan
    rmse_spike = np.sqrt(np.mean((a[spike_mask] - p[spike_mask])**2)) if spike_mask.sum() > 0 else np.nan
    metrics[arm] = {"RMSE": rmse, "MAE": mae, "MAPE": mape, "Dir%": direction,
                    "RMSE_base": rmse_base, "RMSE_spike": rmse_spike, "N": len(a)}

print(f"\n{'Arm':<35s} | {'RMSE':>7s} | {'MAE':>7s} | {'MAPE%':>7s} | {'Dir%':>6s} | {'N':>4s}")
print("-" * 80)
for arm in ARM_NAMES:
    m = metrics[arm]
    print(f"{arm:<35s} | {m['RMSE']:7.3f} | {m['MAE']:7.3f} | {m['MAPE']:6.1f}% | {m['Dir%']:5.1f}% | {m['N']:4d}")

# DM test: Arm 1 vs each
print("\n--- Diebold-Mariano Test (vs Arm 1) ---")
e1 = np.array(results["Arm1_Baseline"]["actuals"]) - np.array(results["Arm1_Baseline"]["preds"])
for arm in ARM_NAMES[1:]:
    e2 = np.array(results[arm]["actuals"]) - np.array(results[arm]["preds"])
    dm_stat, p_val = dm_test(e1, e2)
    direction = "BETTER" if dm_stat > 0 else "WORSE"
    sig = "***" if p_val < 0.01 else "**" if p_val < 0.05 else "*" if p_val < 0.10 else "n.s."
    print(f"  Arm1 vs {arm}: DM={dm_stat:+.3f}, p={p_val:.4f} {sig} ({direction})")

# Feature importance
print("\n--- Feature Importance (Top 10 per arm) ---")
for arm in ARM_NAMES:
    fi = feat_importance[arm]
    if not fi:
        continue
    sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:10]
    total = sum(v for _, v in sorted_fi) or 1
    print(f"\n  {arm}:")
    for feat_name, imp in sorted_fi:
        print(f"    {feat_name:<30s} {imp/total*100:5.1f}%")

# Regime RMSE
print("\n--- RMSE by Regime (PT hour groups) ---")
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
# Save results
# =========================================================================
OUT = PROJECT_ROOT / "output"
FIG = OUT / "figures"

for arm in ARM_NAMES:
    rdf = pd.DataFrame({
        "Time": results[arm]["times"],
        "Actual": results[arm]["actuals"],
        "Predicted": results[arm]["preds"],
        "is_spike": results[arm]["is_spike"],
    }).set_index("Time")
    rdf.to_parquet(PROJECT_ROOT / "data" / "processed" / f"exp_ff_{arm.lower()}.parquet")

# Figure 1: RMSE comparison
fig, ax = plt.subplots(figsize=(10, 6))
arms_short = ["Arm1\nBaseline", "Arm6\nFF-Fourier", "Arm7\nFF-Median"]
rmses = [metrics[a]["RMSE"] for a in ARM_NAMES]
colors = ["steelblue", "coral", "seagreen"]
bars = ax.bar(arms_short, rmses, color=colors, edgecolor="k", linewidth=0.5)
for bar, val in zip(bars, rmses):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f"{val:.3f}",
            ha="center", va="bottom", fontsize=12, fontweight="bold")
ax.set_ylabel("RMSE ($/MWh)")
ax.set_title("Feature Factory Experiment: RMSE Comparison")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "exp_ff_rmse_comparison.png", dpi=150)
plt.close()

# Figure 2: Feature importance comparison (Arm 1 vs Arm 6)
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for idx, arm in enumerate(["Arm1_Baseline", "Arm6_FeatureFactory_Fourier"]):
    ax = axes[idx]
    fi = feat_importance[arm]
    sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:15]
    total = sum(v for _, v in sorted_fi) or 1
    names = [n for n, _ in sorted_fi]
    vals = [v/total*100 for _, v in sorted_fi]
    ax.barh(names[::-1], vals[::-1], color=colors[idx], alpha=0.8)
    ax.set_xlabel("Importance (%)")
    ax.set_title(f"{arm} — Top 15 Features")
    ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "exp_ff_feature_importance.png", dpi=150)
plt.close()

# Figure 3: Regime RMSE comparison
fig, ax = plt.subplots(figsize=(12, 6))
regime_names = ["Solar(10-15)", "EveRamp(16-20)", "Night(21-06)", "Morning(07-09)"]
x = np.arange(len(regime_names))
w = 0.25
for idx, arm in enumerate(ARM_NAMES):
    a = np.array(results[arm]["actuals"])
    p = np.array(results[arm]["preds"])
    t = pd.DatetimeIndex(results[arm]["times"]).tz_convert("America/Los_Angeles")
    h = t.hour
    regime_masks = [
        (h >= 10) & (h <= 15),
        (h >= 16) & (h <= 20),
        (h >= 21) | (h <= 6),
        (h >= 7) & (h <= 9),
    ]
    regime_rmses = [np.sqrt(np.mean((a[m] - p[m])**2)) if m.sum() > 0 else 0 for m in regime_masks]
    ax.bar(x + idx*w, regime_rmses, w, label=arm.split("_", 1)[1], color=colors[idx], edgecolor="k", linewidth=0.5)
ax.set_xticks(x + w)
ax.set_xticklabels(regime_names)
ax.set_ylabel("RMSE ($/MWh)")
ax.set_title("RMSE by Market Regime")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "exp_ff_regime_rmse.png", dpi=150)
plt.close()

# =========================================================================
# Markdown report
# =========================================================================
m1, m6, m7 = metrics["Arm1_Baseline"], metrics["Arm6_FeatureFactory_Fourier"], metrics["Arm7_FeatureFactory_Median"]
e6 = np.array(results["Arm6_FeatureFactory_Fourier"]["actuals"]) - np.array(results["Arm6_FeatureFactory_Fourier"]["preds"])
e7 = np.array(results["Arm7_FeatureFactory_Median"]["actuals"]) - np.array(results["Arm7_FeatureFactory_Median"]["preds"])
dm6_stat, dm6_p = dm_test(e1, e6)
dm7_stat, dm7_p = dm_test(e1, e7)

report = f"""# Feature Factory Experiment Results

> Date: 2026-04-07 | OOS: {WF_START.date()} ~ {WF_END.date()} | {iteration} WF windows | {m1['N']} hours

## Core Question

Does replacing raw features with domain-informed derived features (Feature Factory)
improve LMP prediction, compared to end-to-end LightGBM with raw features?

## Results

| Arm | RMSE | MAE | MAPE% | Dir% | vs Arm1 |
|-----|------|-----|-------|------|---------|
| Arm 1 (Baseline) | **{m1['RMSE']:.3f}** | {m1['MAE']:.3f} | {m1['MAPE']:.1f} | {m1['Dir%']:.1f} | — |
| Arm 6 (FF-Fourier) | {m6['RMSE']:.3f} | {m6['MAE']:.3f} | {m6['MAPE']:.1f} | {m6['Dir%']:.1f} | DM={dm6_stat:+.3f}, p={dm6_p:.4f} |
| Arm 7 (FF-Median) | {m7['RMSE']:.3f} | {m7['MAE']:.3f} | {m7['MAPE']:.1f} | {m7['Dir%']:.1f} | DM={dm7_stat:+.3f}, p={dm7_p:.4f} |

## Experiment Design

- **Arm 1**: raw 32 features → LightGBM → predict LMP (baseline)
- **Arm 6**: Feature Factory (Fourier seasonal + OLS fundamental) → ~25 derived features → LightGBM → predict LMP
- **Arm 7**: Feature Factory (hourly median seasonal + OLS fundamental) → ~25 derived features → LightGBM → predict LMP

**Key design principle**: Stage 2 sees ONLY derived features. No original features. No shortcuts.

## Feature Factory Design

Stage 1 generates {len(factory_feature_names) if factory_feature_names else '~25'} derived features in 8 categories:
1. Seasonal intelligence: seasonal_pred, deviation_lag1/24/168
2. Fundamental intelligence: fundamental_pred, supply_curve_position, peaker_zone
3. Residual dynamics: residual_diff1/24, deviation_roll24_mean
4. Volatility regime: ewma_vol, vol_ratio, vol_regime_high
5. Price regime: price_zscore
6. Spike risk: neg_price_24h_count, recent_max_deviation
7. LMP components: energy/congestion/loss lag1
8. Market regime: solar_peak, evening_ramp, night, morning indicators

## Interpretation

{'Arm 6/7 beat Arm 1 — the Feature Factory approach works.' if min(m6['RMSE'], m7['RMSE']) < m1['RMSE'] else 'Arm 1 still wins — raw features contain information that the Feature Factory does not fully capture.'}

## Figures
- `exp_ff_rmse_comparison.png` — RMSE bar chart
- `exp_ff_feature_importance.png` — Feature importance: raw vs derived
- `exp_ff_regime_rmse.png` — RMSE by market regime
"""

report_path = OUT / "experiment_feature_factory_results.md"
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report)

print(f"\nReport: {report_path}")
print(f"Figures: {FIG}/exp_ff_*.png")
print("\n[DONE]")
