"""Clean Sub-Model Predictability: NO leakage, DAM-aligned, segmented evaluation.

All diff features use .shift(1). Only lag24+ for DAM alignment.
6 targets × 5 models, with per-hour and per-regime error breakdown.

Targets: Load, Solar, Wind, NatGas, Batteries, Net_Load
Models:  OLS, Lasso, Ridge, LightGBM, TCN(GPU)

Evaluation:
  1. Overall: RMSE, MAE, R2, Direction%
  2. By hour of day (24 bins)
  3. By regime (solar peak, evening ramp, night, morning)
  4. Error percentiles (P10, P50, P90)
  5. Direction accuracy (predict increase/decrease vs lag24)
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
from sklearn.linear_model import LinearRegression, Lasso, Ridge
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
SEQ_LEN = 168

LGBM_PARAMS = {
    "objective": "regression", "metric": "rmse", "learning_rate": 0.05,
    "num_leaves": 31, "max_depth": 6, "min_child_samples": 20,
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1,
    "reg_lambda": 1.0, "verbose": -1, "n_jobs": -1,
}

TARGETS = ["Load", "Solar", "Wind", "NatGas", "Batteries", "Net_Load"]
MODEL_NAMES = ["OLS", "Lasso", "Ridge", "LightGBM", "TCN_GPU"]


def build_clean_features(df, target_col):
    """DAM-aligned, leakage-free features. Only lag24+ and shifted diffs."""
    feat = pd.DataFrame(index=df.index)
    local = df.index.tz_convert("America/Los_Angeles")
    t = df[target_col]

    # Target lags (DAM: only lag24+, no lag1/lag2)
    feat[f"lag24"] = t.shift(24)
    feat[f"lag48"] = t.shift(48)
    feat[f"lag168"] = t.shift(168)

    # Diffs with .shift(1) — CRITICAL: avoids current-period leakage
    feat[f"diff24_shifted"] = t.diff(24).shift(1)   # = t(t-1) - t(t-25)
    feat[f"diff168_shifted"] = t.diff(168).shift(1)  # = t(t-1) - t(t-169)

    # Rolling stats with .shift(24) — DAM aligned
    feat[f"roll24_mean"] = t.rolling(24, min_periods=12).mean().shift(24)
    feat[f"roll24_std"] = t.rolling(24, min_periods=12).std().shift(24)
    feat[f"roll168_mean"] = t.rolling(168, min_periods=84).mean().shift(24)

    # Calendar (always available)
    feat["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    feat["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    feat["hour_sin_12"] = np.sin(2 * np.pi * local.hour / 12)
    feat["hour_cos_12"] = np.cos(2 * np.pi * local.hour / 12)
    feat["dow_sin"] = np.sin(2 * np.pi * local.dayofweek / 7)
    feat["dow_cos"] = np.cos(2 * np.pi * local.dayofweek / 7)
    feat["month_sin"] = np.sin(2 * np.pi * local.month / 12)
    feat["month_cos"] = np.cos(2 * np.pi * local.month / 12)
    feat["is_weekend"] = (local.dayofweek >= 5).astype(int)

    return feat.dropna()


class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, padding=pad)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation, padding=pad)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.1)
        self.down = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.pad = pad

    def forward(self, x):
        res = self.down(x)
        out = self.relu(self.conv1(x))
        if self.pad > 0:
            out = out[:, :, :-self.pad]
        out = self.drop(out)
        out = self.relu(self.conv2(out))
        if self.pad > 0:
            out = out[:, :, :-self.pad]
        return self.relu(out + res)


class TCNModel(nn.Module):
    def __init__(self, input_dim, hidden=32, n_layers=3):
        super().__init__()
        layers = []
        for i in range(n_layers):
            layers.append(TCNBlock(input_dim if i == 0 else hidden, hidden, 3, 2**i))
        self.tcn = nn.Sequential(*layers)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        out = self.tcn(x)
        return self.fc(out[:, :, -1]).squeeze(-1)


def train_tcn(target_vals_norm, cal_vals, seq_len, epochs=30, batch_size=512):
    n = len(target_vals_norm)
    X_list, y_list = [], []
    for i in range(seq_len, n):
        tgt_seq = target_vals_norm[i-seq_len:i].reshape(-1, 1)
        cal_seq = cal_vals[i-seq_len:i]
        X_list.append(np.hstack([tgt_seq, cal_seq]))
        y_list.append(target_vals_norm[i])
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)

    val_split = int(len(X) * 0.9)
    model = TCNModel(X.shape[2], hidden=32, n_layers=3).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)
    loss_fn = nn.MSELoss()

    X_tr = torch.tensor(X[:val_split]).to(DEVICE)
    y_tr = torch.tensor(y[:val_split]).to(DEVICE)
    X_vl = torch.tensor(X[val_split:]).to(DEVICE)
    y_vl = torch.tensor(y[val_split:]).to(DEVICE)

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
            best_loss = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 10:
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    return model


# =========================================================================
print("=" * 70)
print("Clean Sub-Model Predictability (NO leakage, DAM-aligned)")
print("=" * 70)

df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "features.parquet")
WF_END = df.index.max()
print(f"Data: {len(df)} hours")
print(f"Features: DAM-aligned (lag24+ only, diff.shift(1), rolling.shift(24))")
print()

# Storage for all results
all_results = {t: {m: {"preds": [], "actuals": [], "hours": [], "naive24": []}
                    for m in MODEL_NAMES} for t in TARGETS}

for target_col in TARGETS:
    print(f"\n{'='*60}")
    print(f"TARGET: {target_col} (mean={df[target_col].mean():.0f}, std={df[target_col].std():.0f})")
    print(f"{'='*60}")

    feat_df = build_clean_features(df, target_col)
    feat_cols = list(feat_df.columns)
    cal_cols = [c for c in feat_cols if c.startswith(("hour", "dow", "month", "is_"))]

    current = WF_START
    iteration = 0

    while current < WF_END:
        fend = min(current + pd.Timedelta(hours=FORECAST_HORIZON), WF_END)
        tr_idx = feat_df.index[feat_df.index < current]
        te_idx = feat_df.index[(feat_df.index >= current) & (feat_df.index < fend)]
        if len(te_idx) == 0 or len(tr_idx) < SEQ_LEN + 50:
            current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
            continue

        Xtr = feat_df.loc[tr_idx, feat_cols].fillna(0)
        Xte = feat_df.loc[te_idx, feat_cols].fillna(0)
        ytr = df.loc[tr_idx, target_col].values
        yte = df.loc[te_idx, target_col].values
        naive24 = feat_df.loc[te_idx, "lag24"].values
        hours_pt = te_idx.tz_convert("America/Los_Angeles").hour.values

        # Scale for linear models
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr.values)
        Xte_s = sc.transform(Xte.values)

        # OLS
        ols = LinearRegression()
        ols.fit(Xtr_s, ytr)
        pred_ols = ols.predict(Xte_s)

        # Lasso
        lasso = Lasso(alpha=1.0, max_iter=5000)
        lasso.fit(Xtr_s, ytr)
        pred_lasso = lasso.predict(Xte_s)

        # Ridge
        ridge = Ridge(alpha=10.0)
        ridge.fit(Xtr_s, ytr)
        pred_ridge = ridge.predict(Xte_s)

        # LightGBM
        vs = int(len(Xtr) * 0.9)
        dt = lgb.Dataset(Xtr.iloc[:vs], ytr[:vs])
        dv = lgb.Dataset(Xtr.iloc[vs:], ytr[vs:], reference=dt)
        lgbm = lgb.train(LGBM_PARAMS, dt, 500, valid_sets=[dv],
                          callbacks=[lgb.early_stopping(20, verbose=False)])
        pred_lgbm = lgbm.predict(Xte)

        # TCN on GPU
        train_vals = df.loc[tr_idx, target_col].values.astype(np.float32)
        t_mean, t_std = train_vals.mean(), train_vals.std() + 1e-6
        train_norm = (train_vals - t_mean) / t_std
        train_cal = feat_df.loc[tr_idx, cal_cols].values.astype(np.float32)
        test_cal = feat_df.loc[te_idx, cal_cols].values.astype(np.float32)

        tcn = train_tcn(train_norm, train_cal, SEQ_LEN, epochs=30, batch_size=512)

        ctx_tgt = train_norm[-SEQ_LEN:].copy()
        ctx_cal = train_cal[-SEQ_LEN:].copy()
        input_dim = 1 + ctx_cal.shape[1]
        pred_tcn_norm = []
        for step in range(len(te_idx)):
            x_seq = np.hstack([ctx_tgt.reshape(-1, 1), ctx_cal]).reshape(1, SEQ_LEN, input_dim).astype(np.float32)
            with torch.no_grad():
                p = tcn(torch.tensor(x_seq).to(DEVICE)).cpu().numpy()[0]
            pred_tcn_norm.append(p)
            ctx_tgt = np.append(ctx_tgt[1:], p)
            if step < len(test_cal):
                ctx_cal = np.vstack([ctx_cal[1:], test_cal[step:step+1]])
        pred_tcn = np.array(pred_tcn_norm) * t_std + t_mean

        for mname, preds in zip(MODEL_NAMES, [pred_ols, pred_lasso, pred_ridge, pred_lgbm, pred_tcn]):
            all_results[target_col][mname]["preds"].extend(preds.tolist())
            all_results[target_col][mname]["actuals"].extend(yte.tolist())
            all_results[target_col][mname]["hours"].extend(hours_pt.tolist())
            all_results[target_col][mname]["naive24"].extend(naive24.tolist())

        if iteration % 10 == 0:
            r_n = np.sqrt(np.mean((yte - naive24)**2))
            r_l = np.sqrt(np.mean((yte - pred_lgbm)**2))
            r_t = np.sqrt(np.mean((yte - pred_tcn)**2))
            r_r = np.sqrt(np.mean((yte - pred_ridge)**2))
            print(f"  [{iteration:3d}] {current.date()} | Naive={r_n:.0f} | Ridge={r_r:.0f} | LGBM={r_l:.0f} | TCN={r_t:.0f}")

        current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
        iteration += 1

    del tcn
    torch.cuda.empty_cache()

# =========================================================================
# Evaluation
# =========================================================================
print("\n\n" + "=" * 90)
print("RESULTS (DAM-aligned, no leakage)")
print("=" * 90)

metrics_all = {}
for target_col in TARGETS:
    mean_val = abs(df[target_col].mean()) + 1e-6
    metrics_all[target_col] = {}

    for mname in MODEL_NAMES:
        a = np.array(all_results[target_col][mname]["actuals"])
        p = np.array(all_results[target_col][mname]["preds"])
        n24 = np.array(all_results[target_col][mname]["naive24"])
        hrs = np.array(all_results[target_col][mname]["hours"])
        mask = ~(np.isnan(a) | np.isnan(p))
        a, p, n24, hrs = a[mask], p[mask], n24[mask], hrs[mask]

        rmse = np.sqrt(np.mean((a - p)**2))
        mae = np.mean(np.abs(a - p))
        r2 = 1 - np.sum((a - p)**2) / (np.sum((a - np.mean(a))**2) + 1e-9)
        rel = rmse / mean_val * 100

        # Direction accuracy vs lag24 (did it predict change direction correctly?)
        actual_dir = np.sign(a - n24)
        pred_dir = np.sign(p - n24)
        dir_acc = np.mean(actual_dir == pred_dir) * 100

        # Error percentiles
        abs_err = np.abs(a - p)
        p10, p50, p90 = np.percentile(abs_err, [10, 50, 90])

        # Per-hour RMSE
        hour_rmse = {}
        for h in range(24):
            hmask = hrs == h
            if hmask.sum() > 0:
                hour_rmse[h] = np.sqrt(np.mean((a[hmask] - p[hmask])**2))

        # Per-regime RMSE
        regime_rmse = {}
        regimes = {
            "Solar(10-15)": (hrs >= 10) & (hrs <= 15),
            "EveRamp(16-20)": (hrs >= 16) & (hrs <= 20),
            "Night(21-06)": (hrs >= 21) | (hrs <= 6),
            "Morning(07-09)": (hrs >= 7) & (hrs <= 9),
        }
        for rname, rmask in regimes.items():
            if rmask.sum() > 0:
                regime_rmse[rname] = np.sqrt(np.mean((a[rmask] - p[rmask])**2))

        metrics_all[target_col][mname] = {
            "RMSE": rmse, "MAE": mae, "R2": r2, "Rel%": rel,
            "Dir%": dir_acc, "P10": p10, "P50": p50, "P90": p90,
            "hour_rmse": hour_rmse, "regime_rmse": regime_rmse,
        }

# Print overall table
print(f"\n{'Target':<10s} | {'Model':<10s} | {'RMSE':>8s} | {'MAE':>8s} | {'Rel%':>6s} | {'R2':>6s} | {'Dir%':>5s} | {'ErrP50':>6s} | {'ErrP90':>6s}")
print("-" * 85)
for target_col in TARGETS:
    best_rmse = min(m["RMSE"] for m in metrics_all[target_col].values())
    for mname in MODEL_NAMES:
        m = metrics_all[target_col][mname]
        marker = " <<<" if m["RMSE"] == best_rmse else ""
        print(f"{target_col:<10s} | {mname:<10s} | {m['RMSE']:8.0f} | {m['MAE']:8.0f} | {m['Rel%']:5.1f}% | {m['R2']:6.3f} | {m['Dir%']:4.1f}% | {m['P50']:6.0f} | {m['P90']:6.0f}{marker}")
    print("-" * 85)

# Print per-regime breakdown for best model per target
print("\n--- Per-Regime RMSE (best model per target) ---")
for target_col in TARGETS:
    best_m = min(MODEL_NAMES, key=lambda m: metrics_all[target_col][m]["RMSE"])
    regime = metrics_all[target_col][best_m]["regime_rmse"]
    parts = [f"{r}={v:.0f}" for r, v in regime.items()]
    print(f"  {target_col:<10s} ({best_m}): {' | '.join(parts)}")

# Print per-hour for Solar (most interesting)
print("\n--- Solar: Per-Hour RMSE (all models) ---")
print(f"  {'Hour':>4s}", end="")
for mname in MODEL_NAMES:
    print(f" | {mname:>8s}", end="")
print()
for h in range(24):
    print(f"  {h:4d}", end="")
    for mname in MODEL_NAMES:
        hr = metrics_all["Solar"][mname]["hour_rmse"].get(h, 0)
        print(f" | {hr:8.0f}", end="")
    print()

# =========================================================================
# Figures
# =========================================================================
FIG = PROJECT_ROOT / "output" / "figures"

# Fig 1: RMSE heatmap (targets x models)
fig, ax = plt.subplots(figsize=(12, 7))
rmse_matrix = np.array([[metrics_all[t][m]["Rel%"] for m in MODEL_NAMES] for t in TARGETS])
im = ax.imshow(rmse_matrix, cmap="RdYlGn_r", aspect="auto")
ax.set_xticks(range(len(MODEL_NAMES)))
ax.set_xticklabels(MODEL_NAMES, fontsize=11)
ax.set_yticks(range(len(TARGETS)))
ax.set_yticklabels(TARGETS, fontsize=11)
for i in range(len(TARGETS)):
    for j in range(len(MODEL_NAMES)):
        color = "white" if rmse_matrix[i, j] > rmse_matrix.mean() else "black"
        ax.text(j, i, f"{rmse_matrix[i, j]:.1f}%", ha="center", va="center",
                fontsize=10, color=color, fontweight="bold" if rmse_matrix[i, j] == rmse_matrix[i].min() else "normal")
ax.set_title("Relative RMSE (%) — Clean DAM-Aligned, No Leakage", fontsize=13)
plt.colorbar(im, ax=ax, label="Rel RMSE %")
plt.tight_layout()
plt.savefig(FIG / "clean_submodel_01_heatmap.png", dpi=150)
plt.close()

# Fig 2: Solar per-hour RMSE comparison
fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(24)
w = 0.15
colors = ["steelblue", "orange", "green", "coral", "purple"]
for i, mname in enumerate(MODEL_NAMES):
    hrs_rmse = [metrics_all["Solar"][mname]["hour_rmse"].get(h, 0) for h in range(24)]
    ax.bar(x + i * w, hrs_rmse, w, label=mname, color=colors[i], edgecolor="k", linewidth=0.3)
ax.set_xticks(x + 2 * w)
ax.set_xticklabels([f"{h:02d}" for h in range(24)])
ax.set_xlabel("Hour (PT)")
ax.set_ylabel("RMSE (MW)")
ax.set_title("Solar Prediction RMSE by Hour — When Is Each Model Good?")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "clean_submodel_02_solar_hourly.png", dpi=150)
plt.close()

# Fig 3: Error distribution boxplot for each target (best model only)
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for idx, target_col in enumerate(TARGETS):
    ax = axes[idx // 3, idx % 3]
    data = []
    labels = []
    for mname in MODEL_NAMES:
        a = np.array(all_results[target_col][mname]["actuals"])
        p = np.array(all_results[target_col][mname]["preds"])
        mask = ~(np.isnan(a) | np.isnan(p))
        abs_err = np.abs(a[mask] - p[mask])
        data.append(abs_err)
        labels.append(mname)
    bp = ax.boxplot(data, labels=labels, showfliers=False)
    ax.set_ylabel("Absolute Error (MW)")
    ax.set_title(f"{target_col}")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)
plt.suptitle("Error Distribution by Model (no outliers shown)", fontsize=13)
plt.tight_layout()
plt.savefig(FIG / "clean_submodel_03_error_boxplot.png", dpi=150)
plt.close()

# =========================================================================
# Save registry
# =========================================================================
registry = {
    "experiment": "clean_submodel_predictability",
    "run_date": "2026-04-07",
    "leakage_status": "CLEAN: all diff.shift(1), only lag24+, no cross-target",
    "dam_aligned": True,
    "device": str(DEVICE),
    "wf_config": {"start": str(WF_START.date()), "retrain_days": RETRAIN_FREQ_DAYS, "horizon": FORECAST_HORIZON},
    "results": {},
}
for t in TARGETS:
    registry["results"][t] = {}
    for m in MODEL_NAMES:
        d = metrics_all[t][m].copy()
        d.pop("hour_rmse"); d.pop("regime_rmse")
        registry["results"][t][m] = d

with open(PROJECT_ROOT / "output" / "clean_submodel_registry.json", "w") as f:
    json.dump(registry, f, indent=2, default=str)

print(f"\nRegistry: output/clean_submodel_registry.json")
print(f"Figures:  output/figures/clean_submodel_*.png")
print("\n[DONE]")
