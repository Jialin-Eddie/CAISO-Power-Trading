"""Sub-Model Predictability Study: How well can we forecast each price driver?

Before predicting LMP, understand the predictability of each underlying driver.
Tests 4 models × 6 targets in walk-forward framework.

Targets: Load, Solar, Wind, NatGas, Batteries, Net_Load
Models:  Naive(lag-24), Ridge, LightGBM, MLP(GPU)

Same WF setup as all other experiments for comparability.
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
import torch
import torch.nn as nn
import json
import warnings
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

WF_START = pd.Timestamp("2025-10-01", tz="UTC")
RETRAIN_FREQ_DAYS = 7
FORECAST_HORIZON = 24

TARGETS = ["Load", "Solar", "Wind", "NatGas", "Batteries", "Net_Load"]

LGBM_PARAMS = {
    "objective": "regression", "metric": "rmse", "learning_rate": 0.05,
    "num_leaves": 31, "max_depth": 6, "min_child_samples": 20,
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1,
    "reg_lambda": 1.0, "verbose": -1, "n_jobs": -1,
}


def build_target_features(df, target_col):
    """Build features for predicting a specific target variable.
    Uses: target's own lags + calendar features. No LMP features."""
    feat = pd.DataFrame(index=df.index)
    local = df.index.tz_convert("America/Los_Angeles")

    # Target's own lags
    feat[f"{target_col}_lag1"] = df[target_col].shift(1)
    feat[f"{target_col}_lag2"] = df[target_col].shift(2)
    feat[f"{target_col}_lag24"] = df[target_col].shift(24)
    feat[f"{target_col}_lag168"] = df[target_col].shift(168)
    feat[f"{target_col}_diff1"] = df[target_col].diff(1)
    feat[f"{target_col}_diff24"] = df[target_col].diff(24)
    feat[f"{target_col}_roll24_mean"] = df[target_col].rolling(24, min_periods=12).mean().shift(1)
    feat[f"{target_col}_roll24_std"] = df[target_col].rolling(24, min_periods=12).std().shift(1)

    # Calendar
    feat["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    feat["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    feat["dow_sin"] = np.sin(2 * np.pi * local.dayofweek / 7)
    feat["dow_cos"] = np.cos(2 * np.pi * local.dayofweek / 7)
    feat["month_sin"] = np.sin(2 * np.pi * local.month / 12)
    feat["month_cos"] = np.cos(2 * np.pi * local.month / 12)
    feat["is_weekend"] = (local.dayofweek >= 5).astype(int)
    feat["hour"] = local.hour

    # NO cross-target features — they cause linear leakage
    # (Net_Load = Load - Solar - Wind → Ridge can perfectly recover any from others)
    # Each target is predicted ONLY from its own lags + calendar

    return feat.dropna()


class SimpleMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(X_train, y_train, epochs=30, batch_size=1024):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train.values)
    y_np = y_train.values.astype(np.float32)

    model = SimpleMLP(X_scaled.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    X_t = torch.tensor(X_scaled, dtype=torch.float32).to(DEVICE)
    y_t = torch.tensor(y_np, dtype=torch.float32).to(DEVICE)

    model.train()
    for epoch in range(epochs):
        for i in range(0, len(X_t), batch_size):
            xb = X_t[i:i+batch_size]
            yb = y_t[i:i+batch_size]
            pred = model(xb)
            loss = loss_fn(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model, scaler


def predict_mlp(model, scaler, X_test):
    X_scaled = scaler.transform(X_test.values)
    X_t = torch.tensor(X_scaled, dtype=torch.float32).to(DEVICE)
    model.eval()
    with torch.no_grad():
        pred = model(X_t).cpu().numpy()
    return pred


# =========================================================================
print("=" * 70)
print("Sub-Model Predictability Study")
print("=" * 70)

df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "features.parquet")
WF_END = df.index.max()
print(f"Data: {df.index.min().date()} to {WF_END.date()} ({len(df)} hours)")
print(f"Targets: {TARGETS}")
print(f"WF: {WF_START.date()} to {WF_END.date()}, retrain={RETRAIN_FREQ_DAYS}d, horizon={FORECAST_HORIZON}h")
print()

MODEL_NAMES = ["Naive_lag24", "Ridge", "LightGBM", "MLP_GPU"]
all_results = {t: {m: {"preds": [], "actuals": []} for m in MODEL_NAMES} for t in TARGETS}

for target_col in TARGETS:
    print(f"\n{'='*50}")
    print(f"TARGET: {target_col} (mean={df[target_col].mean():.0f}, std={df[target_col].std():.0f})")
    print(f"{'='*50}")

    feat_df = build_target_features(df, target_col)
    feat_cols = [c for c in feat_df.columns]

    current = WF_START
    iteration = 0

    while current < WF_END:
        fend = min(current + pd.Timedelta(hours=FORECAST_HORIZON), WF_END)
        # Align with feat_df (which has dropna)
        train_mask = (feat_df.index < current)
        test_mask = (feat_df.index >= current) & (feat_df.index < fend)
        train_idx = feat_df.index[train_mask]
        test_idx = feat_df.index[test_mask]

        if len(test_idx) == 0 or len(train_idx) < 168:
            current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
            continue

        X_train = feat_df.loc[train_idx, feat_cols].fillna(-999)
        y_train = df.loc[train_idx, target_col]
        X_test = feat_df.loc[test_idx, feat_cols].fillna(-999)
        y_test = df.loc[test_idx, target_col]
        actuals = y_test.values

        # Naive lag-24
        naive24 = df.loc[test_idx, f"{target_col}_lag24"].values if f"{target_col}_lag24" in df.columns else df[target_col].shift(24).loc[test_idx].values
        # Use feat_df's lag24 instead
        naive24 = feat_df.loc[test_idx, f"{target_col}_lag24"].values

        # Ridge
        scaler_r = StandardScaler()
        X_tr_s = scaler_r.fit_transform(X_train.values)
        X_te_s = scaler_r.transform(X_test.values)
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_tr_s, y_train.values)
        pred_ridge = ridge.predict(X_te_s)

        # LightGBM
        val_split = int(len(X_train) * 0.9)
        dtrain = lgb.Dataset(X_train.iloc[:val_split], y_train.iloc[:val_split])
        dval = lgb.Dataset(X_train.iloc[val_split:], y_train.iloc[val_split:], reference=dtrain)
        lgbm = lgb.train(LGBM_PARAMS, dtrain, num_boost_round=500,
                          valid_sets=[dval], callbacks=[lgb.early_stopping(20, verbose=False)])
        pred_lgbm = lgbm.predict(X_test)

        # MLP on GPU
        mlp_model, mlp_scaler = train_mlp(X_train, y_train, epochs=20, batch_size=1024)
        pred_mlp = predict_mlp(mlp_model, mlp_scaler, X_test)

        for model_name, preds in zip(MODEL_NAMES, [naive24, pred_ridge, pred_lgbm, pred_mlp]):
            all_results[target_col][model_name]["preds"].extend(preds.tolist())
            all_results[target_col][model_name]["actuals"].extend(actuals.tolist())

        if iteration % 10 == 0:
            rmse_lgbm = np.sqrt(np.mean((actuals - pred_lgbm)**2))
            rmse_naive = np.sqrt(np.mean((actuals - naive24)**2))
            print(f"  [{iteration:3d}] {current.date()} | Naive={rmse_naive:.1f} | LGBM={rmse_lgbm:.1f}")

        current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
        iteration += 1

    del mlp_model
    torch.cuda.empty_cache()

# =========================================================================
# Compute metrics
# =========================================================================
print("\n\n" + "=" * 90)
print("RESULTS SUMMARY")
print("=" * 90)

metrics_all = {}
for target_col in TARGETS:
    metrics_all[target_col] = {}
    mean_val = df[target_col].mean()
    for model_name in MODEL_NAMES:
        a = np.array(all_results[target_col][model_name]["actuals"])
        p = np.array(all_results[target_col][model_name]["preds"])
        mask = ~(np.isnan(a) | np.isnan(p))
        a, p = a[mask], p[mask]
        rmse = np.sqrt(np.mean((a - p)**2))
        mae = np.mean(np.abs(a - p))
        mape = np.mean(np.abs((a - p) / (a + 1e-6))) * 100
        r2 = 1 - np.sum((a - p)**2) / np.sum((a - np.mean(a))**2)
        rel_rmse = rmse / mean_val * 100
        metrics_all[target_col][model_name] = {
            "RMSE": rmse, "MAE": mae, "MAPE%": mape, "R2": r2,
            "Rel_RMSE%": rel_rmse, "N": len(a),
        }

# Print table
print(f"\n{'Target':<12s} | {'Model':<12s} | {'RMSE':>10s} | {'MAE':>10s} | {'MAPE%':>7s} | {'R2':>6s} | {'Rel%':>6s} | {'Best?':>5s}")
print("-" * 85)

best_models = {}
for target_col in TARGETS:
    best_rmse = float("inf")
    best_model = ""
    for model_name in MODEL_NAMES:
        m = metrics_all[target_col][model_name]
        if m["RMSE"] < best_rmse:
            best_rmse = m["RMSE"]
            best_model = model_name
    best_models[target_col] = best_model

    for model_name in MODEL_NAMES:
        m = metrics_all[target_col][model_name]
        is_best = " <<<" if model_name == best_model else ""
        print(f"{target_col:<12s} | {model_name:<12s} | {m['RMSE']:10.1f} | {m['MAE']:10.1f} | {m['MAPE%']:6.1f}% | {m['R2']:6.3f} | {m['Rel_RMSE%']:5.1f}% |{is_best}")
    print("-" * 85)

# Predictability ranking
print("\n--- Predictability Ranking (by best model R2) ---")
ranking = sorted(best_models.keys(), key=lambda t: metrics_all[t][best_models[t]]["R2"], reverse=True)
for i, t in enumerate(ranking):
    bm = best_models[t]
    m = metrics_all[t][bm]
    print(f"  {i+1}. {t:<12s} R2={m['R2']:.4f}  RMSE={m['RMSE']:.1f}  RelRMSE={m['Rel_RMSE%']:.1f}%  Best={bm}")

# =========================================================================
# Figures
# =========================================================================
FIG = PROJECT_ROOT / "output" / "figures"

# Figure 1: RMSE comparison heatmap
fig, ax = plt.subplots(figsize=(12, 7))
rmse_matrix = np.array([[metrics_all[t][m]["Rel_RMSE%"] for m in MODEL_NAMES] for t in TARGETS])
im = ax.imshow(rmse_matrix, cmap="RdYlGn_r", aspect="auto")
ax.set_xticks(range(len(MODEL_NAMES)))
ax.set_xticklabels(MODEL_NAMES, fontsize=11)
ax.set_yticks(range(len(TARGETS)))
ax.set_yticklabels(TARGETS, fontsize=11)
for i in range(len(TARGETS)):
    for j in range(len(MODEL_NAMES)):
        ax.text(j, i, f"{rmse_matrix[i, j]:.1f}%", ha="center", va="center", fontsize=10,
                fontweight="bold" if rmse_matrix[i, j] == rmse_matrix[i].min() else "normal")
ax.set_title("Relative RMSE (%) by Target × Model — Lower = Better", fontsize=13)
plt.colorbar(im, ax=ax, label="Rel RMSE %")
plt.tight_layout()
plt.savefig(FIG / "submodel_01_rmse_heatmap.png", dpi=150)
plt.close()

# Figure 2: R2 bar chart
fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(TARGETS))
w = 0.2
colors = ["gray", "steelblue", "coral", "seagreen"]
for i, model_name in enumerate(MODEL_NAMES):
    r2s = [metrics_all[t][model_name]["R2"] for t in TARGETS]
    ax.bar(x + i * w, r2s, w, label=model_name, color=colors[i], edgecolor="k", linewidth=0.5)
ax.set_xticks(x + 1.5 * w)
ax.set_xticklabels(TARGETS)
ax.set_ylabel("R2")
ax.set_title("Prediction R2 by Target × Model")
ax.legend()
ax.grid(axis="y", alpha=0.3)
ax.set_ylim(0, 1.05)
plt.tight_layout()
plt.savefig(FIG / "submodel_02_r2_comparison.png", dpi=150)
plt.close()

# Figure 3: Best model per target — actual vs predicted scatter
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for idx, target_col in enumerate(TARGETS):
    ax = axes[idx // 3, idx % 3]
    bm = best_models[target_col]
    a = np.array(all_results[target_col][bm]["actuals"])
    p = np.array(all_results[target_col][bm]["preds"])
    mask = ~(np.isnan(a) | np.isnan(p))
    a, p = a[mask], p[mask]
    ax.scatter(a, p, alpha=0.15, s=5, c="steelblue")
    lims = [min(a.min(), p.min()), max(a.max(), p.max())]
    ax.plot(lims, lims, "r--", linewidth=1)
    m = metrics_all[target_col][bm]
    ax.set_title(f"{target_col} ({bm})\nR2={m['R2']:.4f}  RMSE={m['RMSE']:.0f}", fontsize=10)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "submodel_03_scatter_best.png", dpi=150)
plt.close()

# =========================================================================
# Save
# =========================================================================
registry = {
    "experiment": "submodel_predictability",
    "run_date": "2026-04-07",
    "wf_config": {"start": str(WF_START.date()), "retrain_days": RETRAIN_FREQ_DAYS, "horizon_hours": FORECAST_HORIZON},
    "models": MODEL_NAMES,
    "targets": TARGETS,
    "lgbm_params": LGBM_PARAMS,
    "mlp_config": {"layers": [64, 32], "epochs": 20, "batch_size": 1024, "device": str(DEVICE)},
    "results": {},
    "predictability_ranking": [],
    "best_models": best_models,
}

for t in TARGETS:
    registry["results"][t] = {}
    for m_name in MODEL_NAMES:
        registry["results"][t][m_name] = metrics_all[t][m_name]

for i, t in enumerate(ranking):
    bm = best_models[t]
    m = metrics_all[t][bm]
    registry["predictability_ranking"].append({
        "rank": i + 1, "target": t, "best_model": bm,
        "R2": m["R2"], "RMSE": m["RMSE"], "Rel_RMSE%": m["Rel_RMSE%"],
    })

with open(PROJECT_ROOT / "output" / "submodel_predictability_registry.json", "w") as f:
    json.dump(registry, f, indent=2, default=str)

# Markdown report
report_lines = [
    "# Sub-Model Predictability Study",
    f"\n> 4 models × 6 targets, walk-forward OOS {WF_START.date()} ~ {WF_END.date()}",
    f"> MLP trained on {DEVICE}",
    "\n## Predictability Ranking\n",
    f"| Rank | Target | Best Model | R2 | RMSE | Rel RMSE% |",
    f"|------|--------|------------|-----|------|-----------|",
]
for item in registry["predictability_ranking"]:
    report_lines.append(
        f"| {item['rank']} | {item['target']} | {item['best_model']} | "
        f"{item['R2']:.4f} | {item['RMSE']:.1f} | {item['Rel_RMSE%']:.1f}% |"
    )

report_lines.append("\n## Implication for FutureBoosting\n")
report_lines.append("Stage 1 forecast quality determines whether FutureBoosting can work.")
report_lines.append("Only targets with R2 > 0.95 and Rel RMSE < 5% are accurate enough")
report_lines.append("to provide genuinely useful forward-looking features for LMP prediction.\n")

with open(PROJECT_ROOT / "output" / "submodel_predictability_results.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"\nRegistry: output/submodel_predictability_registry.json")
print(f"Report:   output/submodel_predictability_results.md")
print(f"Figures:  output/figures/submodel_*.png")
print("\n[DONE]")
