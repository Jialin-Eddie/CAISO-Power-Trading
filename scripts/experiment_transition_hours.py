"""Optimize PT 08:00 and PT 16:00 — Duck Curve Transition Hours.

These two hours have 2-4x worse RMSE than average:
  PT 08 (sunrise): RMSE=1.862 vs night avg=0.60
  PT 16 (ramp start): RMSE=2.023 vs night avg=0.60

Strategies:
  1. Baseline: global model (all hours)
  2. Hour-specific model: trained ONLY on that hour's historical data
  3. Transition features: solar/load ramp rates, adjacent hour behavior
  4. Hour-specific + transition features (combined)
  5. Regime-split: separate models for transition vs non-transition hours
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
from sklearn.metrics import mean_squared_error
from scipy import stats
import json
import warnings
warnings.filterwarnings("ignore")

LEAKY_COLS = ["Load", "Solar", "Wind", "NatGas", "Batteries", "Net_Load", "hour_x_solar"]
LGBM_PARAMS = {
    "objective": "regression", "metric": "rmse", "learning_rate": 0.05,
    "num_leaves": 63, "max_depth": 8, "min_child_samples": 20,
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1,
    "reg_lambda": 1.0, "verbose": -1, "n_jobs": -1,
}
# Smaller model for hour-specific (less data)
LGBM_PARAMS_SMALL = {**LGBM_PARAMS, "num_leaves": 31, "max_depth": 6, "min_child_samples": 10}

WF_START = pd.Timestamp("2025-10-01", tz="UTC")
RETRAIN_FREQ_DAYS = 7
FORECAST_HORIZON = 24
TARGET_HOURS_PT = [8, 16]  # The two worst hours


def add_transition_features(df_slice):
    """Add features specifically designed for duck curve transitions.

    PT 08: Solar starting up, load ramping up → price dropping
    PT 16: Solar declining, load still high → price spiking
    """
    feat = df_slice.copy()

    # Solar ramp rate (how fast solar changed yesterday at this hour)
    if "Solar_lag1" in feat.columns:
        # Solar change between lag24 and lag25 (rate at this hour yesterday)
        feat["solar_ramp_lag24"] = feat.get("Solar_lag1", 0) - df_slice.get("Solar_lag1", pd.Series(0, index=df_slice.index)).shift(1)

    # Adjacent hour price changes (momentum into transition)
    if "LMP_lag1" in feat.columns and "LMP_lag2" in feat.columns:
        feat["price_momentum_2h"] = feat["LMP_lag1"] - feat["LMP_lag2"]

    # Price at same hour yesterday vs 2 days ago (daily trend at this hour)
    if "LMP_lag24" in feat.columns and "LMP_lag168" in feat.columns:
        feat["lmp_trend_24_168"] = feat["LMP_lag24"] - feat["LMP_lag168"]

    # Load change momentum
    if "Load_lag1" in feat.columns and "Load_lag24" in feat.columns:
        feat["load_change_vs_yesterday"] = feat["Load_lag1"] - feat["Load_lag24"]

    # Volatility at this hour (recent)
    if "LMP_roll24_std" in feat.columns:
        feat["recent_vol"] = feat["LMP_roll24_std"]

    # Energy component momentum
    if "Energy_lag1" in feat.columns and "Congestion_lag1" in feat.columns:
        feat["energy_congestion_ratio"] = feat["Energy_lag1"] / (feat["Congestion_lag1"].abs() + 0.01)

    # Deviation from rolling mean (is price abnormally high/low?)
    if "LMP_lag1" in feat.columns and "LMP_roll24_mean" in feat.columns:
        feat["price_deviation"] = feat["LMP_lag1"] - feat["LMP_roll24_mean"]

    # Net load proxy change (if available)
    if "Net_Load_lag1" in feat.columns and "Load_lag24" in feat.columns:
        feat["netload_change"] = feat.get("Net_Load_lag1", 0) - feat.get("Load_lag24", 0) * 0.6

    return feat


# =========================================================================
print("=" * 70)
print("Transition Hour Optimization: PT 08:00 & PT 16:00")
print("=" * 70)

df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "features.parquet")
WF_END = df.index.max()
BASE_FEATURES = [c for c in df.columns if c not in ["LMP", "is_spike"] + LEAKY_COLS]

# Add PT hour column
df["pt_hour"] = df.index.tz_convert("America/Los_Angeles").hour

print(f"Data: {len(df)} hours")
print(f"Target hours: PT {TARGET_HOURS_PT}")
print(f"Base features: {len(BASE_FEATURES)}")

# Add transition features to full df
df_aug = add_transition_features(df[BASE_FEATURES + ["LMP", "is_spike", "pt_hour"]].copy())
TRANS_FEATURES = [c for c in df_aug.columns if c not in df.columns and c not in ["LMP", "is_spike", "pt_hour"]]
print(f"Transition features added: {TRANS_FEATURES}")

ALL_FEATURES = BASE_FEATURES + TRANS_FEATURES

STRATEGIES = [
    "S1_Global",           # Current global model (baseline)
    "S2_HourSpecific",     # Model trained ONLY on target hour data
    "S3_TransFeatures",    # Global model + transition features
    "S4_HourSpec+Trans",   # Hour-specific + transition features
    "S5_TransitionSplit",  # Separate model for transition(07-09,15-17) vs rest
]

results = {h: {s: {"preds": [], "actuals": []} for s in STRATEGIES} for h in TARGET_HOURS_PT}
feat_imp = {h: {s: {} for s in STRATEGIES} for h in TARGET_HOURS_PT}

current = WF_START
iteration = 0

while current < WF_END:
    fend = min(current + pd.Timedelta(hours=FORECAST_HORIZON), WF_END)
    train_df = df[df.index < current].copy()
    test_df = df[(df.index >= current) & (df.index < fend)].copy()

    train_aug = df_aug[df_aug.index < current].copy()
    test_aug = df_aug[(df_aug.index >= current) & (df_aug.index < fend)].copy()

    if len(test_df) == 0 or len(train_df) < 500:
        current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
        continue

    for target_hour in TARGET_HOURS_PT:
        # Filter test data for this hour
        test_hour_mask = test_df["pt_hour"] == target_hour
        if test_hour_mask.sum() == 0:
            continue

        test_h = test_df[test_hour_mask]
        test_h_aug = test_aug[test_aug.index.isin(test_h.index)]
        actuals = test_h["LMP"].values

        # ── S1: Global model (all hours, base features) ──
        Xtr = train_df[BASE_FEATURES].fillna(-999)
        ytr = train_df["LMP"]
        Xte = test_h[BASE_FEATURES].fillna(-999)
        vs = int(len(Xtr) * 0.9)
        dt = lgb.Dataset(Xtr.iloc[:vs], ytr.iloc[:vs])
        dv = lgb.Dataset(Xtr.iloc[vs:], ytr.iloc[vs:], reference=dt)
        m = lgb.train(LGBM_PARAMS, dt, 1000, valid_sets=[dv], callbacks=[lgb.early_stopping(30, verbose=False)])
        pred_s1 = m.predict(Xte)
        results[target_hour]["S1_Global"]["preds"].extend(pred_s1.tolist())
        results[target_hour]["S1_Global"]["actuals"].extend(actuals.tolist())
        for col, imp in zip(BASE_FEATURES, m.feature_importance(importance_type="gain")):
            feat_imp[target_hour]["S1_Global"][col] = feat_imp[target_hour]["S1_Global"].get(col, 0) + imp

        # ── S2: Hour-specific model (ONLY this hour's data) ──
        train_h = train_df[train_df["pt_hour"] == target_hour]
        if len(train_h) > 50:
            Xtr_h = train_h[BASE_FEATURES].fillna(-999)
            ytr_h = train_h["LMP"]
            vs_h = max(int(len(Xtr_h) * 0.9), len(Xtr_h) - 30)
            dt_h = lgb.Dataset(Xtr_h.iloc[:vs_h], ytr_h.iloc[:vs_h])
            dv_h = lgb.Dataset(Xtr_h.iloc[vs_h:], ytr_h.iloc[vs_h:], reference=dt_h)
            m_h = lgb.train(LGBM_PARAMS_SMALL, dt_h, 500, valid_sets=[dv_h], callbacks=[lgb.early_stopping(20, verbose=False)])
            pred_s2 = m_h.predict(Xte)
        else:
            pred_s2 = pred_s1  # fallback
        results[target_hour]["S2_HourSpecific"]["preds"].extend(pred_s2.tolist())
        results[target_hour]["S2_HourSpecific"]["actuals"].extend(actuals.tolist())
        if len(train_h) > 50:
            for col, imp in zip(BASE_FEATURES, m_h.feature_importance(importance_type="gain")):
                feat_imp[target_hour]["S2_HourSpecific"][col] = feat_imp[target_hour]["S2_HourSpecific"].get(col, 0) + imp

        # ── S3: Global model + transition features ──
        Xtr_t = train_aug[ALL_FEATURES].fillna(-999)
        Xte_t = test_h_aug[ALL_FEATURES].fillna(-999) if len(test_h_aug) > 0 else test_h[BASE_FEATURES].fillna(-999)
        if len(Xte_t.columns) == len(ALL_FEATURES):
            vs_t = int(len(Xtr_t) * 0.9)
            dt_t = lgb.Dataset(Xtr_t.iloc[:vs_t], ytr.iloc[:vs_t])
            dv_t = lgb.Dataset(Xtr_t.iloc[vs_t:], ytr.iloc[vs_t:], reference=dt_t)
            m_t = lgb.train(LGBM_PARAMS, dt_t, 1000, valid_sets=[dv_t], callbacks=[lgb.early_stopping(30, verbose=False)])
            pred_s3 = m_t.predict(Xte_t)
        else:
            pred_s3 = pred_s1
        results[target_hour]["S3_TransFeatures"]["preds"].extend(pred_s3.tolist())
        results[target_hour]["S3_TransFeatures"]["actuals"].extend(actuals.tolist())
        if len(Xte_t.columns) == len(ALL_FEATURES):
            for col, imp in zip(ALL_FEATURES, m_t.feature_importance(importance_type="gain")):
                feat_imp[target_hour]["S3_TransFeatures"][col] = feat_imp[target_hour]["S3_TransFeatures"].get(col, 0) + imp

        # ── S4: Hour-specific + transition features ──
        train_h_aug = train_aug[train_aug["pt_hour"] == target_hour] if "pt_hour" in train_aug.columns else train_h
        if len(train_h_aug) > 50 and len(Xte_t.columns) == len(ALL_FEATURES):
            Xtr_ht = train_h_aug[ALL_FEATURES].fillna(-999)
            ytr_ht = train_h_aug["LMP"] if "LMP" in train_h_aug.columns else train_df.loc[train_h_aug.index, "LMP"]
            vs_ht = max(int(len(Xtr_ht) * 0.9), len(Xtr_ht) - 30)
            dt_ht = lgb.Dataset(Xtr_ht.iloc[:vs_ht], ytr_ht.iloc[:vs_ht])
            dv_ht = lgb.Dataset(Xtr_ht.iloc[vs_ht:], ytr_ht.iloc[vs_ht:], reference=dt_ht)
            m_ht = lgb.train(LGBM_PARAMS_SMALL, dt_ht, 500, valid_sets=[dv_ht], callbacks=[lgb.early_stopping(20, verbose=False)])
            pred_s4 = m_ht.predict(Xte_t)
        else:
            pred_s4 = pred_s2
        results[target_hour]["S4_HourSpec+Trans"]["preds"].extend(pred_s4.tolist())
        results[target_hour]["S4_HourSpec+Trans"]["actuals"].extend(actuals.tolist())

        # ── S5: Transition-split model (train on transition hours 07-09, 15-17 only) ──
        transition_mask = train_df["pt_hour"].isin([7, 8, 9, 15, 16, 17])
        train_trans = train_df[transition_mask]
        if len(train_trans) > 100:
            Xtr_tr = train_trans[BASE_FEATURES].fillna(-999)
            ytr_tr = train_trans["LMP"]
            vs_tr = int(len(Xtr_tr) * 0.9)
            dt_tr = lgb.Dataset(Xtr_tr.iloc[:vs_tr], ytr_tr.iloc[:vs_tr])
            dv_tr = lgb.Dataset(Xtr_tr.iloc[vs_tr:], ytr_tr.iloc[vs_tr:], reference=dt_tr)
            m_tr = lgb.train(LGBM_PARAMS, dt_tr, 1000, valid_sets=[dv_tr], callbacks=[lgb.early_stopping(30, verbose=False)])
            pred_s5 = m_tr.predict(Xte)
        else:
            pred_s5 = pred_s1
        results[target_hour]["S5_TransitionSplit"]["preds"].extend(pred_s5.tolist())
        results[target_hour]["S5_TransitionSplit"]["actuals"].extend(actuals.tolist())

    if iteration % 5 == 0:
        for h in TARGET_HOURS_PT:
            if results[h]["S1_Global"]["actuals"]:
                a = np.array(results[h]["S1_Global"]["actuals"])
                p1 = np.array(results[h]["S1_Global"]["preds"])
                p2 = np.array(results[h]["S2_HourSpecific"]["preds"])
                p4 = np.array(results[h]["S4_HourSpec+Trans"]["preds"])
                r1 = np.sqrt(np.mean((a-p1)**2))
                r2 = np.sqrt(np.mean((a-p2)**2))
                r4 = np.sqrt(np.mean((a-p4)**2))
                print(f"  [{iteration:3d}] PT{h:02d} | Global={r1:.3f} | HourSpec={r2:.3f} | HrSpec+Trans={r4:.3f}")

    current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
    iteration += 1

# =========================================================================
print("\n" + "=" * 70)
print("RESULTS: Transition Hour Optimization")
print("=" * 70)

all_metrics = {}
for h in TARGET_HOURS_PT:
    print(f"\n--- PT {h:02d}:00 ---")
    baseline_rmse = None
    print(f"  {'Strategy':<22s} | {'RMSE':>7s} | {'MAE':>7s} | {'Delta':>8s} | {'Improve':>8s}")
    print(f"  {'-'*60}")

    all_metrics[h] = {}
    for s in STRATEGIES:
        a = np.array(results[h][s]["actuals"])
        p = np.array(results[h][s]["preds"])
        if len(a) == 0: continue
        mask = ~(np.isnan(a) | np.isnan(p)); a, p = a[mask], p[mask]
        rmse = np.sqrt(np.mean((a - p)**2))
        mae = np.mean(np.abs(a - p))
        if baseline_rmse is None:
            baseline_rmse = rmse
        delta = rmse - baseline_rmse
        improve = (1 - rmse / baseline_rmse) * 100
        marker = " <<<" if improve > 1 else ""
        print(f"  {s:<22s} | {rmse:7.3f} | {mae:7.3f} | {delta:+8.4f} | {improve:+7.1f}%{marker}")
        all_metrics[h][s] = {"RMSE": rmse, "MAE": mae, "delta": delta, "improve_pct": improve}

# Feature importance comparison for hour-specific models
print("\n--- Feature Importance: What matters at transition hours? ---")
for h in TARGET_HOURS_PT:
    print(f"\n  PT {h:02d}:00 — S2 (HourSpecific) vs S1 (Global):")
    fi_s1 = feat_imp[h].get("S1_Global", {})
    fi_s2 = feat_imp[h].get("S2_HourSpecific", {})

    if fi_s2:
        total_s1 = sum(fi_s1.values()) or 1
        total_s2 = sum(fi_s2.values()) or 1

        # Show top features where hour-specific differs most from global
        all_feats = set(list(fi_s1.keys()) + list(fi_s2.keys()))
        diffs = []
        for f in all_feats:
            pct_s1 = fi_s1.get(f, 0) / total_s1 * 100
            pct_s2 = fi_s2.get(f, 0) / total_s2 * 100
            diffs.append((f, pct_s1, pct_s2, pct_s2 - pct_s1))

        diffs.sort(key=lambda x: abs(x[3]), reverse=True)
        print(f"    {'Feature':<25s} | {'Global%':>8s} | {'HourSpec%':>9s} | {'Shift':>8s}")
        for f, p1, p2, d in diffs[:10]:
            print(f"    {f:<25s} | {p1:7.1f}% | {p2:8.1f}% | {d:+7.1f}%")

# =========================================================================
# Figures
# =========================================================================
FIG = PROJECT_ROOT / "output" / "figures"

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for idx, h in enumerate(TARGET_HOURS_PT):
    ax = axes[idx]
    strats = [s for s in STRATEGIES if s in all_metrics[h]]
    rmses = [all_metrics[h][s]["RMSE"] for s in strats]
    colors = ["gray", "steelblue", "coral", "seagreen", "purple"][:len(strats)]
    bars = ax.bar(range(len(strats)), rmses, color=colors, edgecolor="k", linewidth=0.5)
    for bar, val in zip(bars, rmses):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(strats)))
    ax.set_xticklabels([s.replace("_", "\n") for s in strats], fontsize=8)
    ax.set_ylabel("RMSE ($/MWh)")
    ax.set_title(f"PT {h:02d}:00 — {'Sunrise Transition' if h == 8 else 'Duck Curve Ramp'}")
    ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "transition_hours_optimization.png", dpi=150)
plt.close()

# Save registry
registry = {
    "experiment": "transition_hour_optimization",
    "target_hours_pt": TARGET_HOURS_PT,
    "strategies": STRATEGIES,
    "transition_features": TRANS_FEATURES,
    "results": {str(h): all_metrics[h] for h in TARGET_HOURS_PT},
}
with open(PROJECT_ROOT / "output" / "transition_hours_registry.json", "w") as f:
    json.dump(registry, f, indent=2, default=str)

print(f"\nFigure: output/figures/transition_hours_optimization.png")
print(f"Registry: output/transition_hours_registry.json")
print("\n[DONE]")
