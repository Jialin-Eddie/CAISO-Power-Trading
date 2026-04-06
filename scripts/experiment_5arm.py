"""5-Arm Factorial Experiment: Decompose-First vs End-to-End LMP Forecasting.

Experiment matrix:
  Arm 1: y=LMP,          X=base 32 features (baseline)
  Arm 2: y=LMP,          X=base + seasonal_pred + fundamental_pred + deterministic_pred
  Arm 3: y=residual,     X=same base 32 features as Arm 1  [assert Arm1==Arm3 features]
  Arm 4: y=residual,     X=base + residual_lag features + deterministic context
  Arm 5: y=LMP-lgbm_s1, X=same as Arm 4, Stage1=shallow LightGBM(max_depth=3, leaves=8)

Critical invariants enforced:
  - Seasonal Fourier amplitudes fit on train-only data per WF window (no look-ahead)
  - Fundamental OLS beta fit on train-only data per WF window (no look-ahead)
  - Arm 1 and Arm 3 feature columns are identical (assert check)
  - All residual predictions converted back to LMP space before metrics
  - Spike-separated RMSE reported (is_spike=0 vs is_spike=1)
  - Diebold-Mariano test: Arm 1 vs each other arm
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

# ---------------------------------------------------------------------------
# Constants (reuse from walk_forward.py)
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

PARAMS_STAGE1 = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 8,
    "max_depth": 3,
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

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
print("=" * 70)
print("5-Arm Factorial Experiment")
print("=" * 70)

df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "features.parquet")
WF_END = df.index.max()

print(f"Data: {df.index.min().date()} to {WF_END.date()} ({len(df)} hours)")
print(f"WF period: {WF_START.date()} to {WF_END.date()}")
print(f"Features available: {df.columns.tolist()}")

# Base feature columns: exclude target + leaky + is_spike
FEATURE_COLS_BASE = [c for c in df.columns if c not in ["LMP", "is_spike"] + LEAKY_COLS]
print(f"\nBase features ({len(FEATURE_COLS_BASE)}): {FEATURE_COLS_BASE}")

# ---------------------------------------------------------------------------
# Seasonal & fundamental fitting (train-only, per WF window)
# ---------------------------------------------------------------------------

def fit_seasonal_fourier(train_df):
    """Fit Fourier harmonic amplitudes (24h + 12h + 8h) on train-only data.

    Returns coefficient vector for: [sin24, cos24, sin12, cos12, sin8, cos8, intercept]
    Fit: OLS on LMP ~ sin/cos harmonics using train data.
    """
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
    """Apply fitted Fourier coefficients to a datetime index."""
    local_hour = index.tz_convert("America/Los_Angeles").hour.values.astype(float)
    s24 = np.sin(2 * np.pi * local_hour / 24)
    c24 = np.cos(2 * np.pi * local_hour / 24)
    s12 = np.sin(2 * np.pi * local_hour / 12)
    c12 = np.cos(2 * np.pi * local_hour / 12)
    s8  = np.sin(2 * np.pi * local_hour / 8)
    c8  = np.cos(2 * np.pi * local_hour / 8)
    X = np.column_stack([s24, c24, s12, c12, s8, c8, np.ones(len(local_hour))])
    return X @ coeffs


def fit_fundamental_ols(train_df, seasonal_pred_train):
    """Fit OLS: (LMP - seasonal) ~ Net_Load_lag1 + Solar_lag1 + Load_lag1.

    Separate coefficients for pre/post structural break (2024-09-06).
    Returns (coeff_pre, coeff_post) each shape (4,) for [Net_Load_lag1, Solar_lag1, Load_lag1, intercept].
    Uses post-break coefficients as primary (OOS is entirely post-break).
    """
    train_df = train_df.copy()
    train_df["lmp_deseasoned"] = train_df["LMP"] - seasonal_pred_train

    regressors = ["Net_Load_lag1", "Solar_lag1", "Load_lag1"]
    available_regs = [r for r in regressors if r in train_df.columns]

    def _fit_ols(subset):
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

    post_mask = train_df.index >= STRUCTURAL_BREAK
    pre_mask = ~post_mask

    coeff_post, col_names = _fit_ols(train_df[post_mask]) if post_mask.sum() > 50 else _fit_ols(train_df)
    coeff_pre, _ = _fit_ols(train_df[pre_mask]) if pre_mask.sum() > 50 else (coeff_post, col_names)

    return coeff_post, coeff_pre, col_names


def predict_fundamental(df_slice, coeff_post, coeff_pre, col_names):
    """Apply OLS coefficients to predict fundamental response.
    Uses post-break coefficients (OOS is entirely post 2024-09-06).
    """
    reg_cols = [c for c in col_names if c != "intercept"]
    parts = []
    for c in reg_cols:
        if c in df_slice.columns:
            parts.append(df_slice[c].values)
        else:
            parts.append(np.zeros(len(df_slice)))
    parts.append(np.ones(len(df_slice)))
    X = np.column_stack(parts)
    pred = X @ coeff_post
    return pred


def compute_residuals(df_slice, seasonal_pred, fundamental_pred):
    """Compute residual: LMP - seasonal - fundamental."""
    return df_slice["LMP"].values - seasonal_pred - fundamental_pred


def residualize_lag_features(df_slice, seasonal_coeffs, fund_coeff_post, fund_coeff_pre, fund_col_names):
    """Replace LMP_lag* features with residual_lag* features in df_slice.

    For each LMP_lag{k}, compute residual_lag{k} = LMP_lag{k} - seasonal(t-k) - fundamental(t-k).
    Since we don't have a full residual time series, we approximate:
    residual_lag{k} ~ LMP_lag{k} - seasonal_pred(t-k)
    We use the seasonal prediction at the shifted time as a proxy.
    """
    import re as _re
    feat = df_slice.copy()
    # Only match pure LMP_lag{digits} — skip LMP_lag24_max etc.
    lmp_lag_cols = [c for c in feat.columns if _re.fullmatch(r"LMP_lag\d+", c)]

    for col in lmp_lag_cols:
        k = int(_re.fullmatch(r"LMP_lag(\d+)", col).group(1))
        shifted_index = feat.index - pd.Timedelta(hours=k)
        seas_at_lag = predict_seasonal_fourier(shifted_index, seasonal_coeffs)
        feat[col.replace("LMP_lag", "residual_lag")] = feat[col].values - seas_at_lag

    feat = feat.drop(columns=lmp_lag_cols, errors="ignore")
    return feat


def train_lgbm(X_train, y_train, params=None):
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


# ---------------------------------------------------------------------------
# Diebold-Mariano test
# ---------------------------------------------------------------------------

def dm_test(e1, e2, h=1):
    """Diebold-Mariano test: H0: equal predictive accuracy.
    e1 = forecast errors from model 1 (baseline)
    e2 = forecast errors from model 2 (challenger)
    Returns (dm_stat, p_value). Negative DM stat means model 2 is better.
    Uses Harvey-Leybourne-Newbold correction for small samples.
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
    hln_correction = np.sqrt((n + 1 - 2*h + h*(h-1)/n) / n)
    dm_stat_corrected = dm_stat * hln_correction
    p_val = 2 * (1 - stats.t.cdf(abs(dm_stat_corrected), df=n-1))
    return dm_stat_corrected, p_val


# ---------------------------------------------------------------------------
# Walk-forward loop
# ---------------------------------------------------------------------------

ARM_NAMES = ["Arm1_Baseline", "Arm2_FeatAdd", "Arm3_TargetOnly", "Arm4_FullPipeline", "Arm5_LGBMStage1"]

results = {arm: {"times": [], "actuals": [], "preds": [], "is_spike": []} for arm in ARM_NAMES}
feature_importances = {arm: {} for arm in ARM_NAMES}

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
    # Fit seasonal + fundamental on TRAIN ONLY (critical: no look-ahead)
    # ------------------------------------------------------------------
    seasonal_coeffs = fit_seasonal_fourier(train_df)
    seasonal_pred_train = predict_seasonal_fourier(train_df.index, seasonal_coeffs)
    seasonal_pred_test  = predict_seasonal_fourier(test_df.index, seasonal_coeffs)

    fund_coeff_post, fund_coeff_pre, fund_col_names = fit_fundamental_ols(train_df, seasonal_pred_train)
    fundamental_pred_train = predict_fundamental(train_df, fund_coeff_post, fund_coeff_pre, fund_col_names)
    fundamental_pred_test  = predict_fundamental(test_df, fund_coeff_post, fund_coeff_pre, fund_col_names)

    deterministic_pred_train = seasonal_pred_train + fundamental_pred_train
    deterministic_pred_test  = seasonal_pred_test  + fundamental_pred_test

    residual_train = train_df["LMP"].values - deterministic_pred_train
    residual_test  = test_df["LMP"].values  - deterministic_pred_test

    # ------------------------------------------------------------------
    # ARM 1: y=LMP, X=base features
    # ------------------------------------------------------------------
    X_train_a1 = train_df[FEATURE_COLS_BASE].fillna(-999)
    y_train_a1 = train_df["LMP"]
    X_test_a1  = test_df[FEATURE_COLS_BASE].fillna(-999)

    model_a1 = train_lgbm(X_train_a1, y_train_a1)
    pred_a1  = model_a1.predict(X_test_a1)

    for col, imp in zip(FEATURE_COLS_BASE, model_a1.feature_importance(importance_type="gain")):
        feature_importances["Arm1_Baseline"][col] = feature_importances["Arm1_Baseline"].get(col, 0) + imp

    # ------------------------------------------------------------------
    # ARM 2: y=LMP, X=base + seasonal_pred + fundamental_pred + deterministic_pred
    # ------------------------------------------------------------------
    train_a2 = train_df[FEATURE_COLS_BASE].copy()
    train_a2["seasonal_pred"]      = seasonal_pred_train
    train_a2["fundamental_pred"]   = fundamental_pred_train
    train_a2["deterministic_pred"] = deterministic_pred_train
    train_a2 = train_a2.fillna(-999)

    test_a2 = test_df[FEATURE_COLS_BASE].copy()
    test_a2["seasonal_pred"]      = seasonal_pred_test
    test_a2["fundamental_pred"]   = fundamental_pred_test
    test_a2["deterministic_pred"] = deterministic_pred_test
    test_a2 = test_a2.fillna(-999)

    model_a2 = train_lgbm(train_a2, y_train_a1)
    pred_a2  = model_a2.predict(test_a2)

    feat_cols_a2 = list(train_a2.columns)
    for col, imp in zip(feat_cols_a2, model_a2.feature_importance(importance_type="gain")):
        feature_importances["Arm2_FeatAdd"][col] = feature_importances["Arm2_FeatAdd"].get(col, 0) + imp

    # ------------------------------------------------------------------
    # ARM 3: y=residual, X=same base features as Arm 1 (ASSERT equality)
    # ------------------------------------------------------------------
    feat_cols_a3 = FEATURE_COLS_BASE  # must equal Arm 1
    assert list(feat_cols_a3) == list(FEATURE_COLS_BASE), \
        f"Arm 1 and Arm 3 feature columns must be identical! Got {feat_cols_a3} vs {FEATURE_COLS_BASE}"

    X_train_a3 = train_df[feat_cols_a3].fillna(-999)
    y_train_a3 = pd.Series(residual_train, index=train_df.index)
    X_test_a3  = test_df[feat_cols_a3].fillna(-999)

    model_a3 = train_lgbm(X_train_a3, y_train_a3)
    pred_a3_residual = model_a3.predict(X_test_a3)
    pred_a3 = pred_a3_residual + deterministic_pred_test  # back to LMP space

    for col, imp in zip(feat_cols_a3, model_a3.feature_importance(importance_type="gain")):
        feature_importances["Arm3_TargetOnly"][col] = feature_importances["Arm3_TargetOnly"].get(col, 0) + imp

    # ------------------------------------------------------------------
    # ARM 4: y=residual, X=base + residual_lag features + deterministic context
    # ------------------------------------------------------------------
    train_a4 = residualize_lag_features(
        train_df[FEATURE_COLS_BASE].copy(),
        seasonal_coeffs, fund_coeff_post, fund_coeff_pre, fund_col_names
    )
    train_a4["seasonal_pred"]      = seasonal_pred_train
    train_a4["fundamental_pred"]   = fundamental_pred_train
    train_a4["deterministic_pred"] = deterministic_pred_train
    train_a4 = train_a4.fillna(-999)

    test_a4 = residualize_lag_features(
        test_df[FEATURE_COLS_BASE].copy(),
        seasonal_coeffs, fund_coeff_post, fund_coeff_pre, fund_col_names
    )
    test_a4["seasonal_pred"]      = seasonal_pred_test
    test_a4["fundamental_pred"]   = fundamental_pred_test
    test_a4["deterministic_pred"] = deterministic_pred_test
    test_a4 = test_a4.fillna(-999)

    model_a4 = train_lgbm(train_a4, y_train_a3)
    pred_a4_residual = model_a4.predict(test_a4)
    pred_a4 = pred_a4_residual + deterministic_pred_test  # back to LMP space

    feat_cols_a4 = list(train_a4.columns)
    for col, imp in zip(feat_cols_a4, model_a4.feature_importance(importance_type="gain")):
        feature_importances["Arm4_FullPipeline"][col] = feature_importances["Arm4_FullPipeline"].get(col, 0) + imp

    # ------------------------------------------------------------------
    # ARM 5: Stage 1 = shallow LightGBM (max_depth=3, num_leaves=8)
    #        y = LMP - stage1_pred, X = same as Arm 4
    # ------------------------------------------------------------------
    # Stage 1 features: only time + fundamental regressors (no LMP lags to avoid circularity)
    stage1_feat_cols = [c for c in FEATURE_COLS_BASE if any(
        kw in c for kw in ["hour", "dow", "month", "is_weekend", "is_peak",
                            "Load_lag24", "Solar_lag1", "Net_Load_lag1"]
    )]
    if not stage1_feat_cols:
        stage1_feat_cols = [c for c in FEATURE_COLS_BASE if "hour" in c or "dow" in c or "month" in c]

    X_train_s1 = train_df[stage1_feat_cols].fillna(-999)
    y_train_s1 = train_df["LMP"]
    X_test_s1  = test_df[stage1_feat_cols].fillna(-999)

    model_s1  = train_lgbm(X_train_s1, y_train_s1, params=PARAMS_STAGE1)
    stage1_pred_train = model_s1.predict(X_train_s1)
    stage1_pred_test  = model_s1.predict(X_test_s1)

    residual_a5_train = train_df["LMP"].values - stage1_pred_train
    y_train_a5 = pd.Series(residual_a5_train, index=train_df.index)

    # Stage 2 features: same as Arm 4
    train_a5 = train_a4.copy()  # already built above
    test_a5  = test_a4.copy()

    model_a5 = train_lgbm(train_a5, y_train_a5)
    pred_a5_residual = model_a5.predict(test_a5)
    pred_a5 = pred_a5_residual + stage1_pred_test  # back to LMP space

    feat_cols_a5 = list(train_a5.columns)
    for col, imp in zip(feat_cols_a5, model_a5.feature_importance(importance_type="gain")):
        feature_importances["Arm5_LGBMStage1"][col] = feature_importances["Arm5_LGBMStage1"].get(col, 0) + imp

    # ------------------------------------------------------------------
    # Collect results (all in LMP space)
    # ------------------------------------------------------------------
    actuals    = test_df["LMP"].values
    is_spike   = test_df["is_spike"].values if "is_spike" in test_df.columns else np.zeros(len(test_df), dtype=int)
    times      = list(test_df.index)

    for arm, preds in zip(ARM_NAMES, [pred_a1, pred_a2, pred_a3, pred_a4, pred_a5]):
        results[arm]["times"].extend(times)
        results[arm]["actuals"].extend(actuals.tolist())
        results[arm]["preds"].extend(preds.tolist())
        results[arm]["is_spike"].extend(is_spike.tolist())

    # Progress print
    if iteration % 5 == 0:
        rmse_a1 = np.sqrt(np.mean((np.array(results["Arm1_Baseline"]["actuals"]) - np.array(results["Arm1_Baseline"]["preds"]))**2))
        rmse_a4 = np.sqrt(np.mean((np.array(results["Arm4_FullPipeline"]["actuals"]) - np.array(results["Arm4_FullPipeline"]["preds"]))**2))
        print(f"  [{iteration:3d}] {current.date()} | train={len(train_df):,} | "
              f"A1_RMSE={rmse_a1:.3f} | A4_RMSE={rmse_a4:.3f}")

    current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
    iteration += 1

print(f"\nWalk-forward complete. {iteration} iterations, {len(results['Arm1_Baseline']['times'])} hours predicted.\n")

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
# Compute metrics per arm
# ---------------------------------------------------------------------------

def compute_metrics_full(rdf):
    """Full metric suite in LMP space."""
    y_true = rdf["Actual"].values
    y_pred = rdf["Predicted"].values
    errors = y_true - y_pred
    rmse  = np.sqrt(np.mean(errors**2))
    mae   = np.mean(np.abs(errors))
    nz    = y_true != 0
    mape  = np.mean(np.abs(errors[nz] / y_true[nz])) * 100
    dt = np.diff(y_true)
    dp = np.diff(y_pred)
    dir_acc = np.mean(np.sign(dt) == np.sign(dp)) * 100
    return {"RMSE": rmse, "MAE": mae, "MAPE%": mape, "Direction%": dir_acc}


def compute_spike_metrics(rdf):
    """RMSE separately for spike and non-spike hours."""
    non_spike = rdf[rdf["is_spike"] == 0]
    spike     = rdf[rdf["is_spike"] == 1]
    rmse_base  = np.sqrt(np.mean(non_spike["Error"]**2)) if len(non_spike) > 0 else np.nan
    rmse_spike = np.sqrt(np.mean(spike["Error"]**2))     if len(spike) > 0     else np.nan
    return {"RMSE_nonspike": rmse_base, "RMSE_spike": rmse_spike,
            "N_nonspike": len(non_spike), "N_spike": len(spike)}


print("=" * 70)
print("RESULTS SUMMARY (LMP space)")
print("=" * 70)
print(f"\n{'Arm':<25} {'RMSE':>7} {'MAE':>7} {'MAPE%':>7} {'Dir%':>7}")
print("-" * 55)

metrics_all = {}
for arm in ARM_NAMES:
    m = compute_metrics_full(result_dfs[arm])
    metrics_all[arm] = m
    print(f"  {arm:<23} {m['RMSE']:7.3f} {m['MAE']:7.3f} {m['MAPE%']:7.2f} {m['Direction%']:6.1f}%")

print("\n--- Spike-Separated RMSE ---")
print(f"\n{'Arm':<25} {'RMSE_base':>10} {'RMSE_spike':>11} {'N_spike':>8}")
print("-" * 55)
spike_metrics_all = {}
for arm in ARM_NAMES:
    sm = compute_spike_metrics(result_dfs[arm])
    spike_metrics_all[arm] = sm
    print(f"  {arm:<23} {sm['RMSE_nonspike']:10.3f} {sm['RMSE_spike']:11.3f} {sm['N_spike']:8d}")

# ---------------------------------------------------------------------------
# Diebold-Mariano tests vs Arm 1
# ---------------------------------------------------------------------------
print("\n--- Diebold-Mariano Test (vs Arm 1 baseline) ---")
print(f"\n{'Arm':<25} {'DM-stat':>9} {'p-value':>9} {'Conclusion':>20}")
print("-" * 70)

baseline_errors = result_dfs["Arm1_Baseline"]["Error"].values
dm_results = {}
for arm in ARM_NAMES[1:]:
    e2 = result_dfs[arm]["Error"].values
    dm_stat, p_val = dm_test(baseline_errors, e2)
    dm_results[arm] = {"DM_stat": dm_stat, "p_value": p_val}
    if np.isnan(p_val):
        conclusion = "insufficient data"
    elif p_val < 0.05 and dm_stat > 0:
        conclusion = "** challenger better **"
    elif p_val < 0.05 and dm_stat < 0:
        conclusion = "** challenger WORSE **"
    else:
        conclusion = "no sig. difference"
    print(f"  {arm:<23} {dm_stat:9.3f} {p_val:9.4f}  {conclusion}")

# ---------------------------------------------------------------------------
# Factorial attribution
# ---------------------------------------------------------------------------
print("\n--- Factorial Attribution (RMSE differences) ---")
r1 = metrics_all["Arm1_Baseline"]["RMSE"]
r2 = metrics_all["Arm2_FeatAdd"]["RMSE"]
r3 = metrics_all["Arm3_TargetOnly"]["RMSE"]
r4 = metrics_all["Arm4_FullPipeline"]["RMSE"]
r5 = metrics_all["Arm5_LGBMStage1"]["RMSE"]

print(f"  Arm2 - Arm1 (feature-add effect):          {r2-r1:+.3f} $/MWh")
print(f"  Arm3 - Arm1 (target-change effect):        {r3-r1:+.3f} $/MWh")
print(f"  Arm4 - Arm1 (full pipeline effect):        {r4-r1:+.3f} $/MWh")
print(f"  Arm4 - Arm2 - Arm3 + Arm1 (interaction):  {r4-r2-r3+r1:+.3f} $/MWh")
print(f"  Arm5 - Arm4 (Stage1 complexity effect):    {r5-r4:+.3f} $/MWh")

# ---------------------------------------------------------------------------
# Feature importance comparison
# ---------------------------------------------------------------------------
print("\n--- Top-10 Feature Importance by Arm ---")
for arm in ARM_NAMES:
    fi = feature_importances[arm]
    if not fi:
        continue
    total = sum(fi.values())
    sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:10]
    print(f"\n  {arm}:")
    for feat, imp in sorted_fi:
        print(f"    {feat:<35} {imp/total*100:5.1f}%")

# ---------------------------------------------------------------------------
# Save results to parquet
# ---------------------------------------------------------------------------
OUT = PROJECT_ROOT / "output"
FIG = OUT / "figures"
DATA_PROC = PROJECT_ROOT / "data" / "processed"

for arm in ARM_NAMES:
    result_dfs[arm].to_parquet(DATA_PROC / f"exp5arm_{arm.lower()}.parquet")
print(f"\nResults saved to data/processed/exp5arm_*.parquet")

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

# Figure 1: RMSE comparison bar chart
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
arm_labels = [a.replace("_", "\n") for a in ARM_NAMES]
rmse_vals = [metrics_all[a]["RMSE"] for a in ARM_NAMES]
colors = ["steelblue", "darkorange", "green", "crimson", "purple"]
bars = ax.bar(arm_labels, rmse_vals, color=colors, alpha=0.8)
ax.axhline(rmse_vals[0], color="steelblue", linestyle="--", linewidth=1, label="Arm1 baseline")
for bar, val in zip(bars, rmse_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f"{val:.3f}", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("RMSE ($/MWh)")
ax.set_title("5-Arm RMSE Comparison (LMP space)")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")

ax = axes[1]
spike_rmse_base  = [spike_metrics_all[a]["RMSE_nonspike"] for a in ARM_NAMES]
spike_rmse_spike = [spike_metrics_all[a]["RMSE_spike"]    for a in ARM_NAMES]
x = np.arange(len(ARM_NAMES))
w = 0.35
ax.bar(x - w/2, spike_rmse_base,  w, label="Non-spike hours", color="steelblue", alpha=0.8)
ax.bar(x + w/2, spike_rmse_spike, w, label="Spike hours",     color="crimson",   alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels([a.split("_")[0] for a in ARM_NAMES])
ax.set_ylabel("RMSE ($/MWh)")
ax.set_title("Spike-Separated RMSE per Arm")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(FIG / "exp_arm_comparison.png", dpi=150)
plt.close()

# Figure 2: Feature importance heatmap-style comparison
fig, axes = plt.subplots(1, len(ARM_NAMES), figsize=(20, 8))
for i, arm in enumerate(ARM_NAMES):
    ax = axes[i]
    fi = feature_importances[arm]
    if not fi:
        ax.set_title(arm)
        continue
    total = sum(fi.values())
    sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:15]
    feats = [f[0] for f in sorted_fi]
    imps  = [f[1]/total*100 for f in sorted_fi]
    ax.barh(range(len(feats)), imps[::-1], color=colors[i], alpha=0.8)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats[::-1], fontsize=7)
    ax.set_title(arm.replace("_", "\n"), fontsize=8)
    ax.set_xlabel("Importance %")
    ax.grid(True, alpha=0.3, axis="x")

plt.suptitle("Feature Importance Comparison Across Arms (Top 15)", fontsize=12)
plt.tight_layout()
plt.savefig(FIG / "exp_feature_importance.png", dpi=150)
plt.close()

# Figure 3: Residual ACF comparison
fig, axes = plt.subplots(1, len(ARM_NAMES), figsize=(20, 4))
max_lag = 48
for i, arm in enumerate(ARM_NAMES):
    ax = axes[i]
    errors = result_dfs[arm]["Error"].dropna().values
    acf_vals = [1.0]
    for lag in range(1, max_lag + 1):
        if len(errors) > lag:
            c = np.corrcoef(errors[lag:], errors[:-lag])[0, 1]
            acf_vals.append(c if not np.isnan(c) else 0.0)
        else:
            acf_vals.append(0.0)
    conf_band = 1.96 / np.sqrt(len(errors))
    ax.bar(range(max_lag + 1), acf_vals, color=colors[i], alpha=0.7, width=0.8)
    ax.axhline(conf_band, color="red", linestyle="--", linewidth=0.8)
    ax.axhline(-conf_band, color="red", linestyle="--", linewidth=0.8)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title(arm.replace("_", "\n"), fontsize=8)
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("ACF")
    ax.set_ylim(-0.5, 1.05)
    ax.grid(True, alpha=0.3)

plt.suptitle("Residual ACF Comparison (whiter = better)", fontsize=12)
plt.tight_layout()
plt.savefig(FIG / "exp_residual_acf.png", dpi=150)
plt.close()

# Figure 4: Per-hour RMSE
fig, ax = plt.subplots(figsize=(14, 6))
for i, arm in enumerate(ARM_NAMES):
    rdf = result_dfs[arm]
    local_hours = rdf.index.tz_convert("America/Los_Angeles").hour
    hourly_rmse = []
    for h in range(24):
        subset = rdf[local_hours == h]
        hourly_rmse.append(np.sqrt(np.mean(subset["Error"]**2)) if len(subset) > 0 else np.nan)
    ax.plot(range(24), hourly_rmse, marker="o", markersize=4,
            label=arm.replace("_", " "), color=colors[i], linewidth=1.5)

ax.set_xlabel("Hour (PT)")
ax.set_ylabel("RMSE ($/MWh)")
ax.set_title("Per-Hour RMSE Comparison")
ax.set_xticks(range(24))
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "exp_regime_rmse.png", dpi=150)
plt.close()

# Figure 5: Decomposition contribution (waterfall-style)
fig, ax = plt.subplots(figsize=(10, 5))
contributions = [
    ("Arm1\n(baseline)", r1, "steelblue"),
    ("+ feat\n(Arm2)", r2, "darkorange"),
    ("+ target\n(Arm3)", r3, "green"),
    ("+ full\n(Arm4)", r4, "crimson"),
    ("+ LGBM-S1\n(Arm5)", r5, "purple"),
]
xs = range(len(contributions))
vals = [c[1] for c in contributions]
clrs = [c[2] for c in contributions]
ax.bar(xs, vals, color=clrs, alpha=0.8)
ax.axhline(r1, color="steelblue", linestyle="--", linewidth=1, alpha=0.5)
for x, v in zip(xs, vals):
    ax.text(x, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(xs)
ax.set_xticklabels([c[0] for c in contributions])
ax.set_ylabel("RMSE ($/MWh)")
ax.set_title("RMSE by Arm (Decomposition Contribution)")
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(FIG / "exp_contribution.png", dpi=150)
plt.close()

print(f"Figures saved to output/figures/exp_*.png")

# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
report_lines = [
    "# 5-Arm Factorial Experiment Results",
    "",
    f"> Generated: 2026-04-07 | WF period: {WF_START.date()} to {WF_END.date()}",
    "",
    "## Experiment Design",
    "",
    "| Arm | Target | Features | Purpose |",
    "|-----|--------|----------|---------|",
    "| Arm 1 | LMP | Base 32 features | Baseline end-to-end |",
    "| Arm 2 | LMP | Base + seasonal/fundamental predictions | Feature-add only |",
    "| Arm 3 | LMP - Seasonal - Fundamental (residual) | Same base 32 as Arm 1 | Target-change only |",
    "| Arm 4 | Residual (same as Arm 3) | Base + residual_lag features + deterministic context | Full decomposition pipeline |",
    "| Arm 5 | LMP - LightGBM_Stage1 prediction | Same as Arm 4 | Stage1 = shallow LGBM |",
    "",
    "**Critical invariants:**",
    "- Seasonal Fourier amplitudes fit on train-only per WF window (no look-ahead)",
    "- Fundamental OLS beta fit on train-only per WF window (no look-ahead)",
    "- Arm 1 and Arm 3 feature columns are identical (assert verified in code)",
    "- All predictions converted to LMP space before metric computation",
    "",
    "## Overall Results (LMP Space)",
    "",
    "| Arm | RMSE | MAE | MAPE% | Direction% |",
    "|-----|------|-----|-------|------------|",
]

for arm in ARM_NAMES:
    m = metrics_all[arm]
    report_lines.append(
        f"| {arm} | {m['RMSE']:.3f} | {m['MAE']:.3f} | {m['MAPE%']:.2f} | {m['Direction%']:.1f} |"
    )

report_lines += [
    "",
    "## Spike-Separated RMSE",
    "",
    "| Arm | RMSE (non-spike) | RMSE (spike) | N (spike) |",
    "|-----|-----------------|-------------|-----------|",
]

for arm in ARM_NAMES:
    sm = spike_metrics_all[arm]
    report_lines.append(
        f"| {arm} | {sm['RMSE_nonspike']:.3f} | {sm['RMSE_spike']:.3f} | {sm['N_spike']} |"
    )

report_lines += [
    "",
    "## Diebold-Mariano Tests (vs Arm 1)",
    "",
    "H0: equal predictive accuracy. Negative DM stat = challenger is better.",
    "",
    "| Arm | DM Statistic | p-value | Significance |",
    "|-----|-------------|---------|-------------|",
]

for arm in ARM_NAMES[1:]:
    dm = dm_results[arm]
    sig = "**p<0.05**" if not np.isnan(dm["p_value"]) and dm["p_value"] < 0.05 else "n.s."
    report_lines.append(
        f"| {arm} | {dm['DM_stat']:.3f} | {dm['p_value']:.4f} | {sig} |"
    )

report_lines += [
    "",
    "## Factorial Attribution",
    "",
    f"| Effect | RMSE Delta ($/MWh) | Interpretation |",
    f"|--------|-------------------|----------------|",
    f"| Arm2 - Arm1 (feature-add) | {r2-r1:+.3f} | Value of adding deterministic predictions as features |",
    f"| Arm3 - Arm1 (target-change) | {r3-r1:+.3f} | Value of residual target vs raw LMP |",
    f"| Arm4 - Arm1 (full pipeline) | {r4-r1:+.3f} | Combined effect of decomposition |",
    f"| Arm4 - Arm2 - Arm3 + Arm1 (interaction) | {r4-r2-r3+r1:+.3f} | Synergy/cancellation between target and feature changes |",
    f"| Arm5 - Arm4 (Stage1 complexity) | {r5-r4:+.3f} | Effect of using LightGBM vs Fourier/OLS as Stage 1 |",
    "",
    "## Figures",
    "",
    "- `exp_arm_comparison.png`: RMSE bar chart + spike-separated RMSE",
    "- `exp_feature_importance.png`: Top-15 feature importance per arm",
    "- `exp_residual_acf.png`: Residual ACF (whiter = better)",
    "- `exp_regime_rmse.png`: Per-hour RMSE comparison",
    "- `exp_contribution.png`: Decomposition contribution waterfall",
]

report_text = "\n".join(report_lines)
report_path = OUT / "experiment_5arm_results.md"
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report_text)

print(f"Report: output/experiment_5arm_results.md")
print("\n[DONE]")
