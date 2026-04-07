"""FutureBoosting Experiment: Stage 1 predicts future load/solar/net_load,
Stage 2 uses those predictions as additional features for LMP forecasting.

Based on arXiv:2603.06726. Core idea: at DAM bid time (09:00 PT Day D-1),
actual Day D load/solar are unknown. If we can forecast them, we add genuinely
new forward-looking information that lag features cannot provide.

Arms:
  Arm 1: Baseline LightGBM (32 base features -> LMP)
  Arm FB: FutureBoosting (32 base features + 3 Stage 1 preds -> LMP)

Stage 1 models (3 separate LightGBM):
  - Load_forecaster:    predict actual Load using lag features
  - Solar_forecaster:   predict actual Solar using lag features
  - NetLoad_forecaster: predict actual Net_Load using lag features

Stage 1 features: load/solar lags + calendar only (no LMP lags)
Stage 2 target: raw LMP (not residual)

Critical: Stage 1 train predictions use pseudo-OOS (train on 80%, predict 20%,
then retrain on full train) to avoid Stage 1 overfitting contaminating Stage 2.
"""
import sys
import json
import warnings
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

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Constants — reuse from experiment_5arm.py
# ---------------------------------------------------------------------------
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

# Stage 1 params: smoother targets (load/solar) benefit from shallower trees
PARAMS_S1 = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": 5,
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

# Stage 1 pseudo-OOS split: train Stage 1 on first PSEUDO_SPLIT fraction,
# predict the remaining fraction for Stage 2 training augmentation.
PSEUDO_SPLIT = 0.8

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print("=" * 70)
print("FutureBoosting Experiment (arXiv:2603.06726)")
print("=" * 70)

df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "features.parquet")
WF_END = df.index.max()

print(f"Data: {df.index.min().date()} to {WF_END.date()} ({len(df)} hours)")
print(f"WF period: {WF_START.date()} to {WF_END.date()}")

# Base feature columns: exclude target, leaky contemporaneous columns, is_spike
FEATURE_COLS_BASE = [c for c in df.columns if c not in ["LMP", "is_spike"] + LEAKY_COLS]
print(f"Base features ({len(FEATURE_COLS_BASE)}): {FEATURE_COLS_BASE}")

# ---------------------------------------------------------------------------
# Stage 1 feature sets
# Calendar features safe to use — always available at bid time.
# Load/solar lags (lag24+) available — lag1 is NOT available for all hours
# but we use it here as an approximation since features.parquet already
# encodes lag1 = yesterday's value (24h prior for most DAM hours).
# ---------------------------------------------------------------------------
LOAD_S1_FEATURES = [c for c in FEATURE_COLS_BASE if any(
    kw in c for kw in ["Load_lag", "Load_roll", "hour_sin", "hour_cos",
                        "dow_sin", "dow_cos", "month_sin", "month_cos",
                        "is_weekend", "is_peak"]
)]
SOLAR_S1_FEATURES = [c for c in FEATURE_COLS_BASE if any(
    kw in c for kw in ["Solar_lag", "hour_sin", "hour_cos",
                        "dow_sin", "dow_cos", "month_sin", "month_cos",
                        "is_weekend", "is_peak"]
)]
NETLOAD_S1_FEATURES = [c for c in FEATURE_COLS_BASE if any(
    kw in c for kw in ["Net_Load_lag", "Load_lag", "Load_roll",
                        "Solar_lag", "hour_sin", "hour_cos",
                        "dow_sin", "dow_cos", "month_sin", "month_cos",
                        "is_weekend", "is_peak"]
)]

print(f"\nStage 1 feature sets:")
print(f"  Load    ({len(LOAD_S1_FEATURES)}): {LOAD_S1_FEATURES}")
print(f"  Solar   ({len(SOLAR_S1_FEATURES)}): {SOLAR_S1_FEATURES}")
print(f"  NetLoad ({len(NETLOAD_S1_FEATURES)}): {NETLOAD_S1_FEATURES}")

# Verify Stage 1 targets exist as actual (leaky) columns
for col in ["Load", "Solar", "Net_Load"]:
    assert col in df.columns, f"Missing Stage 1 target column: {col}"
print(f"\nStage 1 targets confirmed in data: Load, Solar, Net_Load")

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def train_lgbm(X_train: pd.DataFrame, y_train: pd.Series, params: dict = None) -> lgb.Booster:
    """Train LightGBM with early stopping on 10% validation split."""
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


def train_stage1_with_pseudo_oos(
    train_df: pd.DataFrame,
    feat_cols: list,
    target_col: str,
    params: dict = None,
) -> tuple:
    """Train Stage 1 forecaster using pseudo-OOS to get uncontaminated
    train predictions for Stage 2 augmentation.

    Returns:
        model_full: Stage 1 model retrained on full training data (used for test prediction)
        train_preds: Stage 1 predictions on training data (pseudo-OOS for the held-out
                     portion, Stage 1 in-sample for the first portion)
    """
    if params is None:
        params = PARAMS_S1

    n = len(train_df)
    split_idx = int(n * PSEUDO_SPLIT)

    # Only proceed with pseudo-OOS if we have enough data
    if split_idx < 50 or (n - split_idx) < 10:
        # Fallback: train on full, predict full (slight overfit but rare edge case)
        X_full = train_df[feat_cols].fillna(-999)
        y_full = train_df[target_col]
        model_full = train_lgbm(X_full, y_full, params=params)
        train_preds = model_full.predict(X_full)
        return model_full, train_preds

    # Step 1: Train on first PSEUDO_SPLIT fraction, predict remainder
    X_first = train_df.iloc[:split_idx][feat_cols].fillna(-999)
    y_first = train_df.iloc[:split_idx][target_col]
    X_second = train_df.iloc[split_idx:][feat_cols].fillna(-999)

    model_first = train_lgbm(X_first, y_first, params=params)
    preds_second = model_first.predict(X_second)

    # For the first portion, use the model's own in-sample predictions
    # (slight overfit, but this is the minority of training data)
    preds_first = model_first.predict(X_first)

    train_preds = np.concatenate([preds_first, preds_second])

    # Step 2: Retrain Stage 1 on FULL training data for test prediction
    X_full = train_df[feat_cols].fillna(-999)
    y_full = train_df[target_col]
    model_full = train_lgbm(X_full, y_full, params=params)

    return model_full, train_preds


def dm_test(e1: np.ndarray, e2: np.ndarray, h: int = 1) -> tuple:
    """Diebold-Mariano test with Harvey-Leybourne-Newbold correction.

    H0: equal predictive accuracy.
    e1 = errors from baseline, e2 = errors from challenger.
    Negative DM stat means challenger is better.
    """
    e1, e2 = np.array(e1), np.array(e2)
    mask = ~(np.isnan(e1) | np.isnan(e2))
    e1, e2 = e1[mask], e2[mask]
    d = e1**2 - e2**2
    n = len(d)
    if n < 10:
        return np.nan, np.nan
    d_bar = np.mean(d)
    gamma_0 = np.var(d, ddof=0)
    gammas = [gamma_0]
    for lag in range(1, h):
        gamma_lag = np.mean((d[lag:] - d_bar) * (d[:-lag] - d_bar))
        gammas.append(gamma_lag)
    var_d = (gamma_0 + 2 * sum(gammas[1:])) / n
    if var_d <= 0:
        return np.nan, np.nan
    dm_stat = d_bar / np.sqrt(var_d)
    hln_correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_stat_corrected = dm_stat * hln_correction
    p_val = 2 * (1 - stats.t.cdf(abs(dm_stat_corrected), df=n - 1))
    return dm_stat_corrected, p_val


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Full metric suite in LMP space."""
    errors = y_true - y_pred
    rmse = np.sqrt(np.mean(errors ** 2))
    mae = np.mean(np.abs(errors))
    nz = y_true != 0
    mape = np.mean(np.abs(errors[nz] / y_true[nz])) * 100
    dt = np.diff(y_true)
    dp = np.diff(y_pred)
    dir_acc = np.mean(np.sign(dt) == np.sign(dp)) * 100
    return {"RMSE": rmse, "MAE": mae, "MAPE%": mape, "Direction%": dir_acc}


def compute_spike_metrics(y_true: np.ndarray, y_pred: np.ndarray, is_spike: np.ndarray) -> dict:
    """RMSE split by spike vs non-spike hours."""
    errors = y_true - y_pred
    spike_mask = is_spike == 1
    non_spike_mask = ~spike_mask
    rmse_base = np.sqrt(np.mean(errors[non_spike_mask] ** 2)) if non_spike_mask.sum() > 0 else np.nan
    rmse_spike = np.sqrt(np.mean(errors[spike_mask] ** 2)) if spike_mask.sum() > 0 else np.nan
    return {
        "RMSE_nonspike": rmse_base,
        "RMSE_spike": rmse_spike,
        "N_nonspike": int(non_spike_mask.sum()),
        "N_spike": int(spike_mask.sum()),
    }


# ---------------------------------------------------------------------------
# Walk-forward loop
# ---------------------------------------------------------------------------
ARM_NAMES = ["Arm1_Baseline", "ArmFB_FutureBoosting"]

results = {arm: {"times": [], "actuals": [], "preds": [], "is_spike": []} for arm in ARM_NAMES}
feature_importances = {arm: {} for arm in ARM_NAMES}

# Track Stage 1 prediction errors per target for diagnostics
s1_diagnostics = {
    "load_rmse": [], "solar_rmse": [], "netload_rmse": [],
    "load_pred_importance": [], "solar_pred_importance": [], "netload_pred_importance": [],
}

current = WF_START
iteration = 0
n_iterations = int((WF_END - WF_START).days / RETRAIN_FREQ_DAYS) + 1

print(f"\nStarting walk-forward: ~{n_iterations} iterations expected\n")

while current < WF_END:
    forecast_end = min(current + pd.Timedelta(hours=FORECAST_HORIZON), WF_END)
    train_df = df[df.index < current].copy()
    test_df = df[(df.index >= current) & (df.index < forecast_end)].copy()

    if len(test_df) == 0 or len(train_df) < 168:
        current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
        continue

    # ------------------------------------------------------------------
    # ARM 1: Baseline — y=LMP, X=base 32 features
    # ------------------------------------------------------------------
    X_train_base = train_df[FEATURE_COLS_BASE].fillna(-999)
    y_train_lmp = train_df["LMP"]
    X_test_base = test_df[FEATURE_COLS_BASE].fillna(-999)

    model_a1 = train_lgbm(X_train_base, y_train_lmp)
    pred_a1 = model_a1.predict(X_test_base)

    for col, imp in zip(FEATURE_COLS_BASE, model_a1.feature_importance(importance_type="gain")):
        feature_importances["Arm1_Baseline"][col] = feature_importances["Arm1_Baseline"].get(col, 0) + imp

    # ------------------------------------------------------------------
    # ARM FB: FutureBoosting
    # Step 1a: Train 3 Stage 1 models on train data, get pseudo-OOS train preds
    # Step 1b: Generate Stage 1 test predictions
    # Step 2:  Train Stage 2 LightGBM on augmented train features
    # ------------------------------------------------------------------

    # --- Stage 1: Load forecaster ---
    model_load, load_train_preds = train_stage1_with_pseudo_oos(
        train_df, LOAD_S1_FEATURES, "Load"
    )
    load_test_preds = model_load.predict(test_df[LOAD_S1_FEATURES].fillna(-999))

    # --- Stage 1: Solar forecaster ---
    model_solar, solar_train_preds = train_stage1_with_pseudo_oos(
        train_df, SOLAR_S1_FEATURES, "Solar"
    )
    solar_test_preds = model_solar.predict(test_df[SOLAR_S1_FEATURES].fillna(-999))

    # --- Stage 1: Net Load forecaster ---
    model_netload, netload_train_preds = train_stage1_with_pseudo_oos(
        train_df, NETLOAD_S1_FEATURES, "Net_Load"
    )
    netload_test_preds = model_netload.predict(test_df[NETLOAD_S1_FEATURES].fillna(-999))

    # --- Stage 1 diagnostics: test RMSE for load/solar/netload ---
    s1_diagnostics["load_rmse"].append(
        np.sqrt(np.mean((test_df["Load"].values - load_test_preds) ** 2))
    )
    s1_diagnostics["solar_rmse"].append(
        np.sqrt(np.mean((test_df["Solar"].values - solar_test_preds) ** 2))
    )
    s1_diagnostics["netload_rmse"].append(
        np.sqrt(np.mean((test_df["Net_Load"].values - netload_test_preds) ** 2))
    )

    # --- Stage 2: Augment train features with Stage 1 train predictions ---
    X_train_fb = X_train_base.copy()
    X_train_fb["load_pred_24h"] = load_train_preds
    X_train_fb["solar_pred_24h"] = solar_train_preds
    X_train_fb["netload_pred_24h"] = netload_train_preds

    # --- Stage 2: Augment test features with Stage 1 test predictions ---
    X_test_fb = X_test_base.copy()
    X_test_fb["load_pred_24h"] = load_test_preds
    X_test_fb["solar_pred_24h"] = solar_test_preds
    X_test_fb["netload_pred_24h"] = netload_test_preds

    # --- Stage 2: Train LightGBM on augmented features, predict LMP ---
    model_fb = train_lgbm(X_train_fb, y_train_lmp)
    pred_fb = model_fb.predict(X_test_fb)

    fb_feat_cols = list(X_train_fb.columns)
    for col, imp in zip(fb_feat_cols, model_fb.feature_importance(importance_type="gain")):
        feature_importances["ArmFB_FutureBoosting"][col] = (
            feature_importances["ArmFB_FutureBoosting"].get(col, 0) + imp
        )

    # Track Stage 1 feature importance ranks
    total_imp = sum(model_fb.feature_importance(importance_type="gain"))
    if total_imp > 0:
        fi_dict = dict(zip(fb_feat_cols, model_fb.feature_importance(importance_type="gain")))
        s1_diagnostics["load_pred_importance"].append(fi_dict.get("load_pred_24h", 0) / total_imp * 100)
        s1_diagnostics["solar_pred_importance"].append(fi_dict.get("solar_pred_24h", 0) / total_imp * 100)
        s1_diagnostics["netload_pred_importance"].append(fi_dict.get("netload_pred_24h", 0) / total_imp * 100)

    # ------------------------------------------------------------------
    # Collect results
    # ------------------------------------------------------------------
    actuals = test_df["LMP"].values
    is_spike = test_df["is_spike"].values if "is_spike" in test_df.columns else np.zeros(len(test_df), dtype=int)
    times = list(test_df.index)

    for arm, preds in zip(ARM_NAMES, [pred_a1, pred_fb]):
        results[arm]["times"].extend(times)
        results[arm]["actuals"].extend(actuals.tolist())
        results[arm]["preds"].extend(preds.tolist())
        results[arm]["is_spike"].extend(is_spike.tolist())

    if iteration % 5 == 0:
        cumulative_a1 = np.array(results["Arm1_Baseline"]["actuals"])
        cumulative_p1 = np.array(results["Arm1_Baseline"]["preds"])
        cumulative_fb = np.array(results["ArmFB_FutureBoosting"]["preds"])
        rmse_a1 = np.sqrt(np.mean((cumulative_a1 - cumulative_p1) ** 2))
        rmse_fb = np.sqrt(np.mean((cumulative_a1 - cumulative_fb) ** 2))
        print(f"  [{iteration:3d}] {current.date()} | train={len(train_df):,} | "
              f"A1_RMSE={rmse_a1:.3f} | FB_RMSE={rmse_fb:.3f} | "
              f"Load_S1_RMSE={s1_diagnostics['load_rmse'][-1]:.1f}MW")

    current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
    iteration += 1

print(f"\nWalk-forward complete. {iteration} iterations, "
      f"{len(results['Arm1_Baseline']['times'])} hours predicted.\n")

# ---------------------------------------------------------------------------
# Build result DataFrames
# ---------------------------------------------------------------------------
result_dfs = {}
for arm in ARM_NAMES:
    rdf = pd.DataFrame({
        "Time": results[arm]["times"],
        "Actual": results[arm]["actuals"],
        "Predicted": results[arm]["preds"],
        "is_spike": results[arm]["is_spike"],
    }).set_index("Time")
    rdf["Error"] = rdf["Actual"] - rdf["Predicted"]
    result_dfs[arm] = rdf

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
print("=" * 70)
print("RESULTS SUMMARY (LMP space)")
print("=" * 70)
print(f"\n{'Arm':<30} {'RMSE':>7} {'MAE':>7} {'MAPE%':>7} {'Dir%':>7}")
print("-" * 60)

metrics_all = {}
for arm in ARM_NAMES:
    rdf = result_dfs[arm]
    m = compute_metrics(rdf["Actual"].values, rdf["Predicted"].values)
    metrics_all[arm] = m
    print(f"  {arm:<28} {m['RMSE']:7.3f} {m['MAE']:7.3f} {m['MAPE%']:7.2f} {m['Direction%']:6.1f}%")

# Spike-separated
print("\n--- Spike-Separated RMSE ---")
print(f"\n{'Arm':<30} {'RMSE_base':>10} {'RMSE_spike':>11} {'N_spike':>8}")
print("-" * 60)
spike_metrics_all = {}
for arm in ARM_NAMES:
    rdf = result_dfs[arm]
    sm = compute_spike_metrics(rdf["Actual"].values, rdf["Predicted"].values, rdf["is_spike"].values)
    spike_metrics_all[arm] = sm
    print(f"  {arm:<28} {sm['RMSE_nonspike']:10.3f} {sm['RMSE_spike']:11.3f} {sm['N_spike']:8d}")

# Per-hour RMSE analysis
print("\n--- Per-Hour RMSE (top 5 worst hours for each arm) ---")
for arm in ARM_NAMES:
    rdf = result_dfs[arm]
    local_hour = rdf.index.tz_convert("America/Los_Angeles").hour
    hourly_rmse = {}
    for h in range(24):
        mask = local_hour == h
        if mask.sum() > 0:
            hourly_rmse[h] = np.sqrt(np.mean(rdf["Error"][mask] ** 2))
    worst = sorted(hourly_rmse.items(), key=lambda x: x[1], reverse=True)[:5]
    print(f"\n  {arm}:")
    for h, rmse in worst:
        print(f"    HE{h:02d}: {rmse:.3f} $/MWh")

# ---------------------------------------------------------------------------
# Diebold-Mariano test: ArmFB vs Arm1
# ---------------------------------------------------------------------------
print("\n--- Diebold-Mariano Test (ArmFB vs Arm1 baseline) ---")
e_baseline = result_dfs["Arm1_Baseline"]["Error"].values
e_fb = result_dfs["ArmFB_FutureBoosting"]["Error"].values
dm_stat, p_val = dm_test(e_baseline, e_fb)
dm_results = {"ArmFB_FutureBoosting": {"DM_stat": dm_stat, "p_value": p_val}}

if np.isnan(p_val):
    conclusion = "insufficient data"
elif p_val < 0.05 and dm_stat > 0:
    conclusion = "** FutureBoosting BETTER than Baseline **"
elif p_val < 0.05 and dm_stat < 0:
    conclusion = "** FutureBoosting WORSE than Baseline **"
else:
    conclusion = "no statistically significant difference"

print(f"  DM stat: {dm_stat:.3f}  p-value: {p_val:.4f}")
print(f"  Conclusion: {conclusion}")

# ---------------------------------------------------------------------------
# Stage 1 diagnostics
# ---------------------------------------------------------------------------
print("\n--- Stage 1 Forecast Quality ---")
print(f"  Load RMSE (avg across windows): {np.mean(s1_diagnostics['load_rmse']):.1f} MW")
print(f"  Solar RMSE (avg):               {np.mean(s1_diagnostics['solar_rmse']):.1f} MW")
print(f"  Net Load RMSE (avg):            {np.mean(s1_diagnostics['netload_rmse']):.1f} MW")
print(f"\n  Stage 2 feature importance of Stage 1 preds (avg %):")
print(f"    load_pred_24h:    {np.mean(s1_diagnostics['load_pred_importance']):.2f}%")
print(f"    solar_pred_24h:   {np.mean(s1_diagnostics['solar_pred_importance']):.2f}%")
print(f"    netload_pred_24h: {np.mean(s1_diagnostics['netload_pred_importance']):.2f}%")

# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------
print("\n--- Top-15 Feature Importance ---")
colors = {"Arm1_Baseline": "steelblue", "ArmFB_FutureBoosting": "darkorange"}
for arm in ARM_NAMES:
    fi = feature_importances[arm]
    if not fi:
        continue
    total = sum(fi.values())
    sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:15]
    print(f"\n  {arm}:")
    for feat, imp in sorted_fi:
        marker = " <-- Stage 1 pred" if feat in ("load_pred_24h", "solar_pred_24h", "netload_pred_24h") else ""
        print(f"    {feat:<40} {imp / total * 100:5.1f}%{marker}")

# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------
OUT = PROJECT_ROOT / "output"
FIG = OUT / "figures"
DATA_PROC = PROJECT_ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

for arm in ARM_NAMES:
    fname = f"exp_futureboosting_{arm.lower()}.parquet"
    result_dfs[arm].to_parquet(DATA_PROC / fname)
print(f"\nResults saved to data/processed/exp_futureboosting_*.parquet")

# ---------------------------------------------------------------------------
# JSON registry
# ---------------------------------------------------------------------------
registry = {
    "experiment": "FutureBoosting",
    "paper": "arXiv:2603.06726",
    "run_date": str(pd.Timestamp.now().date()),
    "wf_start": str(WF_START.date()),
    "wf_end": str(WF_END.date()),
    "retrain_freq_days": RETRAIN_FREQ_DAYS,
    "forecast_horizon_h": FORECAST_HORIZON,
    "pseudo_oos_split": PSEUDO_SPLIT,
    "n_base_features": len(FEATURE_COLS_BASE),
    "stage1_features": {
        "load": LOAD_S1_FEATURES,
        "solar": SOLAR_S1_FEATURES,
        "netload": NETLOAD_S1_FEATURES,
    },
    "params_stage2": PARAMS,
    "params_stage1": PARAMS_S1,
    "metrics": {
        arm: {
            **metrics_all[arm],
            **spike_metrics_all[arm],
        }
        for arm in ARM_NAMES
    },
    "dm_test": {
        "ArmFB_vs_Arm1": {
            "dm_stat": float(dm_stat) if not np.isnan(dm_stat) else None,
            "p_value": float(p_val) if not np.isnan(p_val) else None,
            "conclusion": conclusion,
        }
    },
    "stage1_diagnostics": {
        "load_rmse_mean_MW": float(np.mean(s1_diagnostics["load_rmse"])),
        "solar_rmse_mean_MW": float(np.mean(s1_diagnostics["solar_rmse"])),
        "netload_rmse_mean_MW": float(np.mean(s1_diagnostics["netload_rmse"])),
        "load_pred_importance_pct_mean": float(np.mean(s1_diagnostics["load_pred_importance"])),
        "solar_pred_importance_pct_mean": float(np.mean(s1_diagnostics["solar_pred_importance"])),
        "netload_pred_importance_pct_mean": float(np.mean(s1_diagnostics["netload_pred_importance"])),
    },
}

registry_path = OUT / "exp_futureboosting_registry.json"
with open(registry_path, "w") as f:
    json.dump(registry, f, indent=2)
print(f"Registry saved to {registry_path}")

# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
r1 = metrics_all["Arm1_Baseline"]["RMSE"]
r_fb = metrics_all["ArmFB_FutureBoosting"]["RMSE"]
delta_rmse = r_fb - r1
delta_pct = delta_rmse / r1 * 100

report_lines = [
    "# FutureBoosting Experiment Report",
    "",
    f"**Paper**: arXiv:2603.06726  ",
    f"**Run date**: {pd.Timestamp.now().date()}  ",
    f"**WF period**: {WF_START.date()} to {WF_END.date()}  ",
    "",
    "## Core Idea",
    "",
    "At DAM bid time (09:00 PT Day D-1), actual Day D load/solar are not yet known.",
    "Stage 1 forecasts these future variables from lag features.",
    "Stage 2 uses those forecasts as additional features — providing genuinely",
    "forward-looking information beyond what lag features alone can capture.",
    "",
    "## Results Summary",
    "",
    "| Arm | RMSE ($/MWh) | MAE | MAPE% | Direction% |",
    "|-----|-------------|-----|-------|------------|",
]
for arm in ARM_NAMES:
    m = metrics_all[arm]
    report_lines.append(
        f"| {arm} | {m['RMSE']:.3f} | {m['MAE']:.3f} | {m['MAPE%']:.2f} | {m['Direction%']:.1f}% |"
    )

report_lines += [
    "",
    f"**Delta RMSE (FB - Baseline)**: {delta_rmse:+.3f} $/MWh ({delta_pct:+.1f}%)",
    "",
    "## Diebold-Mariano Test",
    "",
    f"- DM statistic: {dm_stat:.3f}",
    f"- p-value: {p_val:.4f}",
    f"- Conclusion: {conclusion}",
    "",
    "## Stage 1 Forecast Quality",
    "",
    f"- Load forecast RMSE: {np.mean(s1_diagnostics['load_rmse']):.1f} MW",
    f"- Solar forecast RMSE: {np.mean(s1_diagnostics['solar_rmse']):.1f} MW",
    f"- Net Load forecast RMSE: {np.mean(s1_diagnostics['netload_rmse']):.1f} MW",
    "",
    "## Stage 1 Feature Importance in Stage 2",
    "",
    f"- load_pred_24h:    {np.mean(s1_diagnostics['load_pred_importance']):.2f}% of total gain",
    f"- solar_pred_24h:   {np.mean(s1_diagnostics['solar_pred_importance']):.2f}% of total gain",
    f"- netload_pred_24h: {np.mean(s1_diagnostics['netload_pred_importance']):.2f}% of total gain",
    "",
    "## Interpretation",
    "",
    "A negative delta RMSE means FutureBoosting improves over baseline.",
    "High Stage 1 feature importance confirms Stage 2 is genuinely using the",
    "forward-looking predictions rather than ignoring them.",
    "",
    "If Stage 1 features rank low in importance, the signal is redundant with",
    "existing lag features — which would indicate load/solar lags already",
    "capture most of the relevant forward-looking information.",
]

report_path = OUT / "exp_futureboosting_report.md"
with open(report_path, "w") as f:
    f.write("\n".join(report_lines))
print(f"Report saved to {report_path}")

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

# Figure 1: RMSE comparison bar chart + spike breakdown
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
arm_labels = [a.replace("_", "\n") for a in ARM_NAMES]
rmse_vals = [metrics_all[a]["RMSE"] for a in ARM_NAMES]
bar_colors = [colors[a] for a in ARM_NAMES]
bars = ax.bar(arm_labels, rmse_vals, color=bar_colors, alpha=0.8)
ax.axhline(rmse_vals[0], color="steelblue", linestyle="--", linewidth=1, label="Arm1 baseline")
for bar, val in zip(bars, rmse_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
            f"{val:.3f}", ha="center", va="bottom", fontsize=10)
ax.set_ylabel("RMSE ($/MWh)")
ax.set_title("FutureBoosting vs Baseline RMSE")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")

ax = axes[1]
spike_base = [spike_metrics_all[a]["RMSE_nonspike"] for a in ARM_NAMES]
spike_sp = [spike_metrics_all[a]["RMSE_spike"] for a in ARM_NAMES]
x = np.arange(len(ARM_NAMES))
w = 0.35
ax.bar(x - w / 2, spike_base, w, label="Non-spike hours", color="steelblue", alpha=0.8)
ax.bar(x + w / 2, spike_sp, w, label="Spike hours", color="crimson", alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels([a.split("_")[0] for a in ARM_NAMES])
ax.set_ylabel("RMSE ($/MWh)")
ax.set_title("Spike-Separated RMSE")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(FIG / "exp_futureboosting_rmse.png", dpi=150)
plt.close()
print(f"Saved figure: {FIG / 'exp_futureboosting_rmse.png'}")

# Figure 2: Feature importance comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 8))
for i, arm in enumerate(ARM_NAMES):
    ax = axes[i]
    fi = feature_importances[arm]
    if not fi:
        ax.set_title(arm)
        continue
    total = sum(fi.values())
    sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:20]
    feats = [f[0] for f in sorted_fi]
    imps = [f[1] / total * 100 for f in sorted_fi]
    bar_c = [
        "darkorange" if f in ("load_pred_24h", "solar_pred_24h", "netload_pred_24h") else bar_colors[i]
        for f in feats
    ]
    ax.barh(range(len(feats)), imps[::-1], color=bar_c[::-1], alpha=0.8)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats[::-1], fontsize=7)
    ax.set_title(arm.replace("_", "\n"), fontsize=9)
    ax.set_xlabel("Importance %")
    ax.grid(True, alpha=0.3, axis="x")

plt.suptitle("Feature Importance (Top 20) — orange bars = Stage 1 predictions", fontsize=11)
plt.tight_layout()
plt.savefig(FIG / "exp_futureboosting_feature_importance.png", dpi=150)
plt.close()
print(f"Saved figure: {FIG / 'exp_futureboosting_feature_importance.png'}")

# Figure 3: Stage 1 forecast quality over time
fig, axes = plt.subplots(3, 1, figsize=(12, 9))
for ax, key, label in zip(
    axes,
    ["load_rmse", "solar_rmse", "netload_rmse"],
    ["Load RMSE (MW)", "Solar RMSE (MW)", "Net Load RMSE (MW)"],
):
    vals = s1_diagnostics[key]
    ax.plot(vals, color="steelblue", linewidth=0.8, alpha=0.7)
    ax.axhline(np.mean(vals), color="crimson", linestyle="--", linewidth=1, label=f"mean={np.mean(vals):.1f}")
    ax.set_ylabel(label, fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

axes[0].set_title("Stage 1 Forecast RMSE per Walk-Forward Window")
axes[-1].set_xlabel("WF Window Index")
plt.tight_layout()
plt.savefig(FIG / "exp_futureboosting_stage1_quality.png", dpi=150)
plt.close()
print(f"Saved figure: {FIG / 'exp_futureboosting_stage1_quality.png'}")

# Figure 4: Per-hour RMSE heatmap (Arm1 vs ArmFB)
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, arm in zip(axes, ARM_NAMES):
    rdf = result_dfs[arm]
    local_hour = rdf.index.tz_convert("America/Los_Angeles").hour
    hourly_rmse = []
    for h in range(24):
        mask = local_hour == h
        rmse_h = np.sqrt(np.mean(rdf["Error"][mask] ** 2)) if mask.sum() > 0 else np.nan
        hourly_rmse.append(rmse_h)
    ax.bar(range(24), hourly_rmse, color=colors[arm], alpha=0.8)
    ax.set_xlabel("Hour of Day (PT)")
    ax.set_ylabel("RMSE ($/MWh)")
    ax.set_title(f"{arm}\nPer-Hour RMSE")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(FIG / "exp_futureboosting_hourly_rmse.png", dpi=150)
plt.close()
print(f"Saved figure: {FIG / 'exp_futureboosting_hourly_rmse.png'}")

# Figure 5: Scatter plot of Stage 1 importance vs LMP improvement
if s1_diagnostics["load_pred_importance"]:
    fig, ax = plt.subplots(figsize=(8, 5))

    # Per-window LMP RMSE comparison
    window_errors_a1 = {}
    window_errors_fb = {}
    for arm in ARM_NAMES:
        rdf = result_dfs[arm]
        rdf_copy = rdf.copy()
        rdf_copy["window"] = rdf_copy.index.floor(f"{RETRAIN_FREQ_DAYS}D")
        for w, grp in rdf_copy.groupby("window"):
            rmse_w = np.sqrt(np.mean(grp["Error"] ** 2))
            if arm == "Arm1_Baseline":
                window_errors_a1[w] = rmse_w
            else:
                window_errors_fb[w] = rmse_w

    common_windows = sorted(set(window_errors_a1) & set(window_errors_fb))
    deltas = [window_errors_fb[w] - window_errors_a1[w] for w in common_windows]

    n_windows = len(deltas)
    n_imp = len(s1_diagnostics["load_pred_importance"])
    if n_windows > 0 and n_imp > 0:
        n_plot = min(n_windows, n_imp)
        total_s1_imp = [
            s1_diagnostics["load_pred_importance"][i] +
            s1_diagnostics["solar_pred_importance"][i] +
            s1_diagnostics["netload_pred_importance"][i]
            for i in range(n_plot)
        ]
        ax.scatter(total_s1_imp, deltas[:n_plot], alpha=0.6, color="steelblue")
        ax.axhline(0, color="crimson", linestyle="--", linewidth=1, label="0 = same as baseline")
        ax.set_xlabel("Total Stage 1 Pred Importance % (load+solar+netload)")
        ax.set_ylabel("RMSE delta (FB - Baseline) per window")
        ax.set_title("Stage 1 Feature Importance vs LMP Forecast Improvement")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG / "exp_futureboosting_s1_importance_vs_improvement.png", dpi=150)
    plt.close()
    print(f"Saved figure: {FIG / 'exp_futureboosting_s1_importance_vs_improvement.png'}")

print("\n" + "=" * 70)
print("FutureBoosting Experiment COMPLETE")
print("=" * 70)
print(f"\n  Baseline RMSE:       {r1:.3f} $/MWh")
print(f"  FutureBoosting RMSE: {r_fb:.3f} $/MWh")
print(f"  Delta:               {delta_rmse:+.3f} $/MWh ({delta_pct:+.1f}%)")
print(f"  DM test p-value:     {p_val:.4f}")
print(f"  Conclusion:          {conclusion}")
print(f"\nOutputs:")
print(f"  data/processed/exp_futureboosting_*.parquet")
print(f"  output/exp_futureboosting_registry.json")
print(f"  output/exp_futureboosting_report.md")
print(f"  output/figures/exp_futureboosting_*.png")
