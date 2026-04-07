"""Sub-Model Features → LMP Prediction: 3 models × 3 feature sets = 9 arms.

Step 1: Best sub-models predict 6 drivers (Load, Solar, Wind, NatGas, Batteries, Net_Load)
Step 2: Use predictions as features for LMP prediction

Feature sets:
  A) Original 32 features only (baseline)
  B) Original 32 + 6 predicted driver features
  C) Only 6 predicted + calendar (no original lag features)

Models:
  1) LightGBM (tree)
  2) Transformer encoder (attention, GPU)
  3) MLP (deep learning, GPU)

Sub-models use DAM-aligned, leakage-free features (lag24+, diff.shift(1)).
Best model per target: LightGBM for Load/Solar, Ridge for Wind/NatGas/Batteries/Net_Load.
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
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy import stats
import torch
import torch.nn as nn
import json
import math
import warnings
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

LEAKY_COLS = ["Load", "Solar", "Wind", "NatGas", "Batteries", "Net_Load", "hour_x_solar"]
LGBM_PARAMS = {
    "objective": "regression", "metric": "rmse", "learning_rate": 0.05,
    "num_leaves": 63, "max_depth": 8, "min_child_samples": 20,
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1,
    "reg_lambda": 1.0, "verbose": -1, "n_jobs": -1,
}
WF_START = pd.Timestamp("2025-10-01", tz="UTC")
RETRAIN_FREQ_DAYS = 7
FORECAST_HORIZON = 24

# Best sub-model per target (from clean study)
BEST_SUBMODEL = {
    "Load": "LightGBM", "Solar": "LightGBM",
    "Wind": "Ridge", "NatGas": "Ridge",
    "Batteries": "Ridge", "Net_Load": "Ridge",
}
SUBMODEL_TARGETS = list(BEST_SUBMODEL.keys())


def build_submodel_features(df, target_col):
    """DAM-aligned, leakage-free features for sub-model."""
    feat = pd.DataFrame(index=df.index)
    local = df.index.tz_convert("America/Los_Angeles")
    t = df[target_col]
    feat["lag24"] = t.shift(24)
    feat["lag48"] = t.shift(48)
    feat["lag168"] = t.shift(168)
    feat["diff24_shifted"] = t.diff(24).shift(1)
    feat["diff168_shifted"] = t.diff(168).shift(1)
    feat["roll24_mean"] = t.rolling(24, min_periods=12).mean().shift(24)
    feat["roll24_std"] = t.rolling(24, min_periods=12).std().shift(24)
    feat["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    feat["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    feat["hour_sin_12"] = np.sin(2 * np.pi * local.hour / 12)
    feat["hour_cos_12"] = np.cos(2 * np.pi * local.hour / 12)
    feat["dow_sin"] = np.sin(2 * np.pi * local.dayofweek / 7)
    feat["dow_cos"] = np.cos(2 * np.pi * local.dayofweek / 7)
    feat["month_sin"] = np.sin(2 * np.pi * local.month / 12)
    feat["month_cos"] = np.cos(2 * np.pi * local.month / 12)
    feat["is_weekend"] = (local.dayofweek >= 5).astype(int)
    return feat


def train_submodel(X_train, y_train, model_type):
    if model_type == "LightGBM":
        vs = int(len(X_train) * 0.9)
        dt = lgb.Dataset(X_train.iloc[:vs], y_train[:vs])
        dv = lgb.Dataset(X_train.iloc[vs:], y_train[vs:], reference=dt)
        params = {**LGBM_PARAMS, "num_leaves": 31, "max_depth": 6}
        m = lgb.train(params, dt, 500, valid_sets=[dv], callbacks=[lgb.early_stopping(20, verbose=False)])
        return m, None
    else:  # Ridge
        sc = StandardScaler()
        X_s = sc.fit_transform(X_train.values)
        m = Ridge(alpha=10.0)
        m.fit(X_s, y_train)
        return m, sc


def predict_submodel(model, scaler, X, model_type):
    if model_type == "LightGBM":
        return model.predict(X)
    else:
        return model.predict(scaler.transform(X.values))


# ── GPU Models for LMP prediction ──
class TransformerLMP(nn.Module):
    def __init__(self, input_dim, d_model=64, n_head=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, n_head, d_model * 2, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, n_layers)
        self.fc = nn.Linear(d_model, 1)
        self.d_model = d_model

    def forward(self, x):
        # x: (batch, features) → treat as (batch, 1, features) single-step
        x = self.input_proj(x).unsqueeze(1)  # (batch, 1, d_model)
        x = self.encoder(x)
        return self.fc(x.squeeze(1)).squeeze(-1)


class MLPLMP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_gpu_model(ModelClass, X_train, y_train, epochs=50, batch_size=1024, lr=1e-3, **kwargs):
    sc = StandardScaler()
    X_s = sc.fit_transform(X_train.values).astype(np.float32)
    y_np = y_train.values.astype(np.float32)

    model = ModelClass(X_s.shape[1], **kwargs).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)
    loss_fn = nn.MSELoss()

    vs = int(len(X_s) * 0.9)
    X_tr = torch.tensor(X_s[:vs]).to(DEVICE)
    y_tr = torch.tensor(y_np[:vs]).to(DEVICE)
    X_vl = torch.tensor(X_s[vs:]).to(DEVICE)
    y_vl = torch.tensor(y_np[vs:]).to(DEVICE)

    best_loss, best_state, patience = float("inf"), None, 0
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(X_tr))
        for i in range(0, len(X_tr), batch_size):
            xb, yb = X_tr[perm[i:i+batch_size]], y_tr[perm[i:i+batch_size]]
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(X_vl), y_vl).item()
        model.train()
        sched.step(vl)
        if vl < best_loss:
            best_loss = vl; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}; patience = 0
        else:
            patience += 1
            if patience >= 10: break
    if best_state: model.load_state_dict(best_state)
    model.eval()
    return model, sc


def predict_gpu_model(model, scaler, X_test):
    X_s = scaler.transform(X_test.values).astype(np.float32)
    X_t = torch.tensor(X_s).to(DEVICE)
    with torch.no_grad():
        return model(X_t).cpu().numpy()


def dm_test(e1, e2):
    e1, e2 = np.array(e1), np.array(e2)
    mask = ~(np.isnan(e1) | np.isnan(e2)); e1, e2 = e1[mask], e2[mask]
    d = e1**2 - e2**2; n = len(d)
    if n < 10: return np.nan, np.nan
    d_bar = np.mean(d); var_d = np.var(d, ddof=0) / n
    if var_d <= 0: return np.nan, np.nan
    dm = d_bar / np.sqrt(var_d)
    hln = np.sqrt((n - 1) / n); dm *= hln
    return dm, 2 * (1 - stats.t.cdf(abs(dm), df=n-1))


# =========================================================================
print("=" * 70)
print("Sub-Model Features -> LMP: 3 Models x 3 Feature Sets")
print("=" * 70)

df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "features.parquet")
WF_END = df.index.max()
BASE_FEATURES = [c for c in df.columns if c not in ["LMP", "is_spike"] + LEAKY_COLS]
CALENDAR_COLS = [c for c in BASE_FEATURES if any(k in c for k in ["hour", "dow", "month", "is_weekend", "is_peak"])]

print(f"Data: {len(df)} hours, Base features: {len(BASE_FEATURES)}, Calendar: {len(CALENDAR_COLS)}")
print(f"Sub-models: {BEST_SUBMODEL}")

FEATURE_SETS = {
    "A_Original": "original",
    "B_Original+Pred": "original+predicted",
    "C_PredOnly": "predicted_only",
}
MODEL_TYPES = {
    "LightGBM": "tree",
    "Transformer": "gpu",
    "MLP": "gpu",
}
ARM_NAMES = [f"{m}_{fs}" for m in MODEL_TYPES for fs in FEATURE_SETS]
print(f"Arms: {ARM_NAMES}")

results = {arm: {"preds": [], "actuals": []} for arm in ARM_NAMES}
feat_importance_lgbm = {fs: {} for fs in FEATURE_SETS}

# Pre-build sub-model feature frames
submodel_feat_frames = {}
for tgt in SUBMODEL_TARGETS:
    submodel_feat_frames[tgt] = build_submodel_features(df, tgt)

current = WF_START
iteration = 0

while current < WF_END:
    fend = min(current + pd.Timedelta(hours=FORECAST_HORIZON), WF_END)
    train_df = df[df.index < current]
    test_df = df[(df.index >= current) & (df.index < fend)]
    if len(test_df) == 0 or len(train_df) < 200:
        current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
        continue

    # ── Step 1: Generate sub-model predictions ──
    pred_features_train = {}
    pred_features_test = {}

    for tgt in SUBMODEL_TARGETS:
        mtype = BEST_SUBMODEL[tgt]
        ff = submodel_feat_frames[tgt]
        ff_train = ff.loc[ff.index.isin(train_df.index)].dropna()
        ff_test = ff.loc[ff.index.isin(test_df.index)].dropna()

        if len(ff_train) < 100 or len(ff_test) == 0:
            pred_features_train[tgt] = np.full(len(train_df), np.nan)
            pred_features_test[tgt] = np.full(len(test_df), np.nan)
            continue

        y_tr = df.loc[ff_train.index, tgt].values
        X_tr = ff_train.fillna(0)
        X_te = ff_test.fillna(0)

        # Pseudo-OOS for training: train on 80%, predict 20%
        split80 = int(len(X_tr) * 0.8)
        m80, sc80 = train_submodel(X_tr.iloc[:split80], y_tr[:split80], mtype)
        pseudo_pred = predict_submodel(m80, sc80, X_tr.iloc[split80:], mtype)

        # Full train for test prediction
        m_full, sc_full = train_submodel(X_tr, y_tr, mtype)
        test_pred = predict_submodel(m_full, sc_full, X_te, mtype)

        # Fill into full-length arrays
        train_preds = np.full(len(train_df), np.nan)
        train_preds[split80:split80+len(pseudo_pred)] = pseudo_pred
        # For first 80%, use a simple lag24 approximation (not sub-model pred)
        lag24_vals = df.loc[train_df.index, tgt].shift(24).values
        train_preds[:split80] = lag24_vals[:split80]

        test_preds = np.full(len(test_df), np.nan)
        test_preds[:len(test_pred)] = test_pred

        pred_features_train[tgt] = train_preds
        pred_features_test[tgt] = test_preds

    # ── Step 2: Build 3 feature sets ──
    # A: Original
    X_train_A = train_df[BASE_FEATURES].fillna(-999)
    X_test_A = test_df[BASE_FEATURES].fillna(-999)

    # B: Original + predicted
    X_train_B = train_df[BASE_FEATURES].copy()
    X_test_B = test_df[BASE_FEATURES].copy()
    for tgt in SUBMODEL_TARGETS:
        X_train_B[f"{tgt}_pred24h"] = pred_features_train[tgt]
        X_test_B[f"{tgt}_pred24h"] = pred_features_test[tgt]
    X_train_B = X_train_B.fillna(-999)
    X_test_B = X_test_B.fillna(-999)

    # C: Predicted only + calendar
    X_train_C = train_df[CALENDAR_COLS].copy()
    X_test_C = test_df[CALENDAR_COLS].copy()
    for tgt in SUBMODEL_TARGETS:
        X_train_C[f"{tgt}_pred24h"] = pred_features_train[tgt]
        X_test_C[f"{tgt}_pred24h"] = pred_features_test[tgt]
    X_train_C = X_train_C.fillna(-999)
    X_test_C = X_test_C.fillna(-999)

    y_train = train_df["LMP"]
    y_test = test_df["LMP"].values

    feature_sets_data = {
        "A_Original": (X_train_A, X_test_A),
        "B_Original+Pred": (X_train_B, X_test_B),
        "C_PredOnly": (X_train_C, X_test_C),
    }

    # ── Step 3: Train 3 models × 3 feature sets ──
    for fs_name, (Xtr, Xte) in feature_sets_data.items():
        # LightGBM
        arm = f"LightGBM_{fs_name}"
        vs = int(len(Xtr) * 0.9)
        dt = lgb.Dataset(Xtr.iloc[:vs], y_train.iloc[:vs])
        dv = lgb.Dataset(Xtr.iloc[vs:], y_train.iloc[vs:], reference=dt)
        m = lgb.train(LGBM_PARAMS, dt, 1000, valid_sets=[dv], callbacks=[lgb.early_stopping(30, verbose=False)])
        pred = m.predict(Xte)
        results[arm]["preds"].extend(pred.tolist())
        results[arm]["actuals"].extend(y_test.tolist())
        for col, imp in zip(Xtr.columns, m.feature_importance(importance_type="gain")):
            feat_importance_lgbm[fs_name][col] = feat_importance_lgbm[fs_name].get(col, 0) + imp

        # Transformer
        arm = f"Transformer_{fs_name}"
        tm, tsc = train_gpu_model(TransformerLMP, Xtr, y_train, epochs=40, batch_size=1024, d_model=64, n_head=4, n_layers=2)
        pred = predict_gpu_model(tm, tsc, Xte)
        results[arm]["preds"].extend(pred.tolist())
        results[arm]["actuals"].extend(y_test.tolist())
        del tm; torch.cuda.empty_cache()

        # MLP
        arm = f"MLP_{fs_name}"
        mm, msc = train_gpu_model(MLPLMP, Xtr, y_train, epochs=40, batch_size=1024)
        pred = predict_gpu_model(mm, msc, Xte)
        results[arm]["preds"].extend(pred.tolist())
        results[arm]["actuals"].extend(y_test.tolist())
        del mm; torch.cuda.empty_cache()

    if iteration % 5 == 0:
        r_base = np.sqrt(np.mean((np.array(results["LightGBM_A_Original"]["actuals"]) - np.array(results["LightGBM_A_Original"]["preds"]))**2))
        r_aug = np.sqrt(np.mean((np.array(results["LightGBM_B_Original+Pred"]["actuals"]) - np.array(results["LightGBM_B_Original+Pred"]["preds"]))**2))
        print(f"  [{iteration:3d}] {current.date()} | LGBM_A={r_base:.3f} | LGBM_B={r_aug:.3f} | delta={r_aug-r_base:+.4f}")

    current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
    iteration += 1

# =========================================================================
print("\n" + "=" * 90)
print("RESULTS: 3 Models x 3 Feature Sets")
print("=" * 90)

baseline_arm = "LightGBM_A_Original"
e_base = np.array(results[baseline_arm]["actuals"]) - np.array(results[baseline_arm]["preds"])

print(f"\n{'Arm':<30s} | {'RMSE':>7s} | {'MAE':>7s} | {'Dir%':>6s} | {'R2':>6s} | {'vs Base':>8s} | {'DM p':>7s}")
print("-" * 90)

metrics_all = {}
for arm in ARM_NAMES:
    a = np.array(results[arm]["actuals"])
    p = np.array(results[arm]["preds"])
    mask = ~(np.isnan(a) | np.isnan(p)); a, p = a[mask], p[mask]
    rmse = np.sqrt(np.mean((a - p)**2))
    mae = np.mean(np.abs(a - p))
    r2 = 1 - np.sum((a - p)**2) / (np.sum((a - np.mean(a))**2) + 1e-9)
    da, dp = np.diff(a), np.diff(p)
    dir_acc = np.mean(np.sign(da) == np.sign(dp)) * 100

    e_arm = a - p
    dm_stat, dm_p = dm_test(e_base[:len(e_arm)], e_arm)
    delta = rmse - np.sqrt(np.mean(e_base**2))

    metrics_all[arm] = {"RMSE": rmse, "MAE": mae, "R2": r2, "Dir%": dir_acc, "DM_stat": dm_stat, "DM_p": dm_p}

    better = "<<<" if delta < -0.01 and dm_p < 0.05 else ""
    print(f"{arm:<30s} | {rmse:7.3f} | {mae:7.3f} | {dir_acc:5.1f}% | {r2:6.4f} | {delta:+8.4f} | {dm_p:7.4f} {better}")

# Feature importance for LightGBM arms
print("\n--- LightGBM Feature Importance: Predicted features ---")
for fs_name in FEATURE_SETS:
    fi = feat_importance_lgbm[fs_name]
    total = sum(fi.values()) or 1
    pred_feats = {k: v for k, v in fi.items() if k.endswith("_pred24h")}
    pred_pct = sum(pred_feats.values()) / total * 100
    print(f"\n  {fs_name} (pred features = {pred_pct:.1f}% of total):")
    sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:10]
    for fname, imp in sorted_fi:
        marker = " <<<" if fname.endswith("_pred24h") else ""
        print(f"    {fname:<30s} {imp/total*100:5.1f}%{marker}")

# =========================================================================
# Figures
# =========================================================================
FIG = PROJECT_ROOT / "output" / "figures"

# Fig 1: 3x3 RMSE comparison
fig, ax = plt.subplots(figsize=(14, 7))
model_names = list(MODEL_TYPES.keys())
fs_names = list(FEATURE_SETS.keys())
x = np.arange(len(fs_names))
w = 0.25
colors = ["coral", "steelblue", "seagreen"]
for i, mname in enumerate(model_names):
    rmses = [metrics_all[f"{mname}_{fs}"]["RMSE"] for fs in fs_names]
    bars = ax.bar(x + i * w, rmses, w, label=mname, color=colors[i], edgecolor="k", linewidth=0.5)
    for bar, val in zip(bars, rmses):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set_xticks(x + w)
ax.set_xticklabels(["A: Original\n(32 feat)", "B: Original+Pred\n(32+6 feat)", "C: Pred Only\n(6+calendar)"])
ax.set_ylabel("RMSE ($/MWh)")
ax.set_title("LMP Prediction: 3 Models x 3 Feature Sets")
ax.legend()
ax.grid(axis="y", alpha=0.3)
base_rmse = metrics_all[baseline_arm]["RMSE"]
ax.axhline(base_rmse, color="red", linestyle="--", linewidth=1, alpha=0.5, label=f"Baseline={base_rmse:.3f}")
ax.legend()
plt.tight_layout()
plt.savefig(FIG / "submodel_lmp_01_rmse_3x3.png", dpi=150)
plt.close()

# Fig 2: Feature importance B vs A
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for idx, fs in enumerate(["A_Original", "B_Original+Pred"]):
    ax = axes[idx]
    fi = feat_importance_lgbm[fs]
    total = sum(fi.values()) or 1
    top = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:15]
    names = [n for n, _ in top]
    vals = [v/total*100 for _, v in top]
    clrs = ["coral" if n.endswith("_pred24h") else "steelblue" for n in names]
    ax.barh(names[::-1], vals[::-1], color=clrs[::-1], edgecolor="k", linewidth=0.3)
    ax.set_xlabel("Importance (%)")
    ax.set_title(f"LightGBM {fs}" + (" (red=predicted)" if "Pred" in fs else ""))
    ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "submodel_lmp_02_importance.png", dpi=150)
plt.close()

# =========================================================================
# Save
# =========================================================================
registry = {
    "experiment": "submodel_features_lmp",
    "run_date": "2026-04-08",
    "design": "3 models (LightGBM/Transformer/MLP) x 3 feature sets (Original/+Pred/PredOnly)",
    "submodels": BEST_SUBMODEL,
    "submodel_features": "DAM-aligned, leakage-free (lag24+, diff.shift(1))",
    "pseudo_oos": "Stage 1 train on 80%, predict 20% for Stage 2 training features",
    "results": {arm: {k: v for k, v in m.items() if k != "DM_stat"} for arm, m in metrics_all.items()},
}
with open(PROJECT_ROOT / "output" / "submodel_lmp_registry.json", "w") as f:
    json.dump(registry, f, indent=2, default=str)

print(f"\nRegistry: output/submodel_lmp_registry.json")
print(f"Figures:  output/figures/submodel_lmp_*.png")
print("\n[DONE]")
