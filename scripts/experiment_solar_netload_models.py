"""Solar & Net_Load model comparison: LightGBM vs Linear vs TCN.

Solar (6.0% rel RMSE) and Net_Load (2.1%) are the weakest sub-models.
Test if different architectures can do better.

Models:
  1. Naive lag-24 (baseline)
  2. LightGBM (current best)
  3. Ridge (linear)
  4. TCN on GPU (temporal convolutional network)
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
from torch.utils.data import DataLoader, TensorDataset
import json
import warnings
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

WF_START = pd.Timestamp("2025-10-01", tz="UTC")
RETRAIN_FREQ_DAYS = 7
FORECAST_HORIZON = 24
SEQ_LEN = 168  # 1 week lookback for TCN

LGBM_PARAMS = {
    "objective": "regression", "metric": "rmse", "learning_rate": 0.05,
    "num_leaves": 31, "max_depth": 6, "min_child_samples": 20,
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1,
    "reg_lambda": 1.0, "verbose": -1, "n_jobs": -1,
}

TARGETS = ["Solar", "Net_Load"]


def build_features(df, target_col):
    feat = pd.DataFrame(index=df.index)
    local = df.index.tz_convert("America/Los_Angeles")
    feat[f"{target_col}_lag1"] = df[target_col].shift(1)
    feat[f"{target_col}_lag2"] = df[target_col].shift(2)
    feat[f"{target_col}_lag24"] = df[target_col].shift(24)
    feat[f"{target_col}_lag168"] = df[target_col].shift(168)
    feat[f"{target_col}_diff1"] = df[target_col].diff(1)
    feat[f"{target_col}_diff24"] = df[target_col].diff(24)
    feat[f"{target_col}_roll24_mean"] = df[target_col].rolling(24, min_periods=12).mean().shift(1)
    feat[f"{target_col}_roll24_std"] = df[target_col].rolling(24, min_periods=12).std().shift(1)
    feat["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    feat["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    feat["hour_sin_12"] = np.sin(2 * np.pi * local.hour / 12)
    feat["hour_cos_12"] = np.cos(2 * np.pi * local.hour / 12)
    feat["dow_sin"] = np.sin(2 * np.pi * local.dayofweek / 7)
    feat["dow_cos"] = np.cos(2 * np.pi * local.dayofweek / 7)
    feat["month_sin"] = np.sin(2 * np.pi * local.month / 12)
    feat["month_cos"] = np.cos(2 * np.pi * local.month / 12)
    feat["is_weekend"] = (local.dayofweek >= 5).astype(int)
    feat["hour"] = local.hour
    return feat.dropna()


# ── TCN Model ──
class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, padding=padding)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation, padding=padding)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.padding = padding

    def forward(self, x):
        res = self.downsample(x)
        out = self.relu(self.conv1(x))
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        out = self.dropout(out)
        out = self.relu(self.conv2(out))
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        out = self.dropout(out)
        return self.relu(out + res)


class TCNModel(nn.Module):
    def __init__(self, input_dim, hidden=32, n_layers=3, kernel_size=3):
        super().__init__()
        layers = []
        for i in range(n_layers):
            in_ch = input_dim if i == 0 else hidden
            layers.append(TCNBlock(in_ch, hidden, kernel_size, dilation=2**i))
        self.tcn = nn.Sequential(*layers)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        # x: (batch, seq_len, features) -> (batch, features, seq_len) for Conv1d
        x = x.permute(0, 2, 1)
        out = self.tcn(x)  # (batch, hidden, seq_len)
        out = out[:, :, -1]  # last timestep
        return self.fc(out).squeeze(-1)


def create_sequences(values, feature_values, seq_len):
    """Create (X_seq, y) pairs for TCN. X includes target history + features."""
    X_list, y_list = [], []
    n_feat = feature_values.shape[1] if feature_values.ndim > 1 else 1
    for i in range(seq_len, len(values)):
        # Combine: target history as channel 0 + feature channels
        target_seq = values[i - seq_len:i].reshape(-1, 1)
        feat_seq = feature_values[i - seq_len:i]
        if feat_seq.ndim == 1:
            feat_seq = feat_seq.reshape(-1, 1)
        x = np.hstack([target_seq, feat_seq])  # (seq_len, 1+n_feat)
        X_list.append(x)
        y_list.append(values[i])
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)


def train_tcn(X_train_seq, y_train_seq, input_dim, epochs=30, batch_size=512, lr=1e-3):
    model = TCNModel(input_dim=input_dim, hidden=32, n_layers=3).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    loss_fn = nn.MSELoss()

    # Split train/val (last 10%)
    val_split = int(len(X_train_seq) * 0.9)
    X_tr = torch.tensor(X_train_seq[:val_split]).to(DEVICE)
    y_tr = torch.tensor(y_train_seq[:val_split]).to(DEVICE)
    X_vl = torch.tensor(X_train_seq[val_split:]).to(DEVICE)
    y_vl = torch.tensor(y_train_seq[val_split:]).to(DEVICE)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    model.train()
    for epoch in range(epochs):
        # Train
        perm = torch.randperm(len(X_tr))
        epoch_loss = 0
        n_batches = 0
        for i in range(0, len(X_tr), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = X_tr[idx], y_tr[idx]
            pred = model(xb)
            loss = loss_fn(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        # Validate
        model.eval()
        with torch.no_grad():
            val_pred = model(X_vl)
            val_loss = loss_fn(val_pred, y_vl).item()
        model.train()

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 10:
                break

    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict_tcn(model, X_seq):
    X_t = torch.tensor(X_seq, dtype=torch.float32).to(DEVICE)
    model.eval()
    with torch.no_grad():
        preds = []
        for i in range(0, len(X_t), 512):
            p = model(X_t[i:i+512]).cpu().numpy()
            preds.append(p)
    return np.concatenate(preds)


# =========================================================================
print("=" * 70)
print("Solar & Net_Load: LightGBM vs Linear vs TCN")
print("=" * 70)

df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "features.parquet")
WF_END = df.index.max()
print(f"Data: {len(df)} hours, Device: {DEVICE}")

MODEL_NAMES = ["Naive_lag24", "Ridge", "LightGBM", "TCN_GPU"]
all_results = {t: {m: {"preds": [], "actuals": []} for m in MODEL_NAMES} for t in TARGETS}

for target_col in TARGETS:
    print(f"\n{'='*50}")
    print(f"TARGET: {target_col} (mean={df[target_col].mean():.0f}, std={df[target_col].std():.0f})")
    print(f"{'='*50}")

    feat_df = build_features(df, target_col)
    feat_cols = list(feat_df.columns)

    # Prepare TCN sequences from the full target + calendar features
    calendar_cols = [c for c in feat_cols if c in ["hour_sin", "hour_cos", "hour_sin_12", "hour_cos_12",
                                                     "dow_sin", "dow_cos", "month_sin", "month_cos", "is_weekend"]]

    current = WF_START
    iteration = 0

    while current < WF_END:
        fend = min(current + pd.Timedelta(hours=FORECAST_HORIZON), WF_END)
        train_mask = feat_df.index < current
        test_mask = (feat_df.index >= current) & (feat_df.index < fend)
        train_idx = feat_df.index[train_mask]
        test_idx = feat_df.index[test_mask]

        if len(test_idx) == 0 or len(train_idx) < SEQ_LEN + 50:
            current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
            continue

        X_train = feat_df.loc[train_idx, feat_cols].fillna(0)
        y_train = df.loc[train_idx, target_col]
        X_test = feat_df.loc[test_idx, feat_cols].fillna(0)
        y_test = df.loc[test_idx, target_col]
        actuals = y_test.values

        # ── Naive lag-24 ──
        naive24 = feat_df.loc[test_idx, f"{target_col}_lag24"].values

        # ── Ridge ──
        scaler_r = StandardScaler()
        X_tr_s = scaler_r.fit_transform(X_train.values)
        X_te_s = scaler_r.transform(X_test.values)
        ridge = Ridge(alpha=10.0)
        ridge.fit(X_tr_s, y_train.values)
        pred_ridge = ridge.predict(X_te_s)

        # ── LightGBM ──
        val_split = int(len(X_train) * 0.9)
        dtrain = lgb.Dataset(X_train.iloc[:val_split], y_train.iloc[:val_split])
        dval = lgb.Dataset(X_train.iloc[val_split:], y_train.iloc[val_split:], reference=dtrain)
        lgbm = lgb.train(LGBM_PARAMS, dtrain, num_boost_round=500,
                          valid_sets=[dval], callbacks=[lgb.early_stopping(20, verbose=False)])
        pred_lgbm = lgbm.predict(X_test)

        # ── TCN on GPU ──
        # Normalize target for TCN
        train_target_vals = df.loc[train_idx, target_col].values.astype(np.float32)
        train_cal_vals = feat_df.loc[train_idx, calendar_cols].values.astype(np.float32)

        t_mean, t_std = train_target_vals.mean(), train_target_vals.std() + 1e-6
        train_target_norm = (train_target_vals - t_mean) / t_std
        train_cal_norm = train_cal_vals  # calendar features already in [-1, 1]

        X_seq_train, y_seq_train = create_sequences(train_target_norm, train_cal_norm, SEQ_LEN)
        input_dim = X_seq_train.shape[2]  # 1 (target) + n_calendar

        tcn_model = train_tcn(X_seq_train, y_seq_train, input_dim, epochs=30, batch_size=512)

        # For test: need last SEQ_LEN values from train as context
        # Predict one step at a time (24 steps)
        context_target = train_target_norm[-SEQ_LEN:].copy()
        context_cal = train_cal_norm[-SEQ_LEN:].copy()
        test_cal_vals = feat_df.loc[test_idx, calendar_cols].values.astype(np.float32)

        pred_tcn_norm = []
        for step in range(len(test_idx)):
            x_seq = np.hstack([context_target.reshape(-1, 1), context_cal]).reshape(1, SEQ_LEN, input_dim)
            p = predict_tcn(tcn_model, x_seq.astype(np.float32))[0]
            pred_tcn_norm.append(p)
            # Shift context
            context_target = np.append(context_target[1:], p)
            if step < len(test_cal_vals):
                context_cal = np.vstack([context_cal[1:], test_cal_vals[step:step+1]])

        pred_tcn = np.array(pred_tcn_norm) * t_std + t_mean

        for model_name, preds in zip(MODEL_NAMES, [naive24, pred_ridge, pred_lgbm, pred_tcn]):
            all_results[target_col][model_name]["preds"].extend(preds.tolist())
            all_results[target_col][model_name]["actuals"].extend(actuals.tolist())

        if iteration % 5 == 0:
            r_n = np.sqrt(np.mean((actuals - naive24)**2))
            r_l = np.sqrt(np.mean((actuals - pred_lgbm)**2))
            r_t = np.sqrt(np.mean((actuals - pred_tcn)**2))
            print(f"  [{iteration:3d}] {current.date()} | Naive={r_n:.0f} | LGBM={r_l:.0f} | TCN={r_t:.0f}")

        current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
        iteration += 1

    del tcn_model
    torch.cuda.empty_cache()

# =========================================================================
print("\n" + "=" * 70)
print("RESULTS")
print("=" * 70)

metrics_all = {}
for target_col in TARGETS:
    mean_val = abs(df[target_col].mean())
    metrics_all[target_col] = {}
    for model_name in MODEL_NAMES:
        a = np.array(all_results[target_col][model_name]["actuals"])
        p = np.array(all_results[target_col][model_name]["preds"])
        mask = ~(np.isnan(a) | np.isnan(p))
        a, p = a[mask], p[mask]
        rmse = np.sqrt(np.mean((a - p)**2))
        mae = np.mean(np.abs(a - p))
        r2 = 1 - np.sum((a - p)**2) / np.sum((a - np.mean(a))**2)
        rel = rmse / mean_val * 100 if mean_val > 0 else 0
        metrics_all[target_col][model_name] = {"RMSE": rmse, "MAE": mae, "R2": r2, "Rel%": rel}

print(f"\n{'Target':<12s} | {'Model':<12s} | {'RMSE':>10s} | {'MAE':>10s} | {'R2':>7s} | {'Rel%':>6s}")
print("-" * 65)
for target_col in TARGETS:
    best_rmse = min(m["RMSE"] for m in metrics_all[target_col].values())
    for model_name in MODEL_NAMES:
        m = metrics_all[target_col][model_name]
        marker = " <<<" if m["RMSE"] == best_rmse else ""
        print(f"{target_col:<12s} | {model_name:<12s} | {m['RMSE']:10.1f} | {m['MAE']:10.1f} | {m['R2']:7.4f} | {m['Rel%']:5.1f}%{marker}")
    print("-" * 65)

# =========================================================================
# Figures
# =========================================================================
FIG = PROJECT_ROOT / "output" / "figures"

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for idx, target_col in enumerate(TARGETS):
    ax = axes[idx]
    rmses = [metrics_all[target_col][m]["RMSE"] for m in MODEL_NAMES]
    colors = ["gray", "steelblue", "coral", "seagreen"]
    bars = ax.bar(MODEL_NAMES, rmses, color=colors, edgecolor="k", linewidth=0.5)
    for bar, val in zip(bars, rmses):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(rmses)*0.01,
                f"{val:.0f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("RMSE (MW)")
    ax.set_title(f"{target_col} Prediction")
    ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "solar_netload_model_comparison.png", dpi=150)
plt.close()

# Save registry
registry = {
    "experiment": "solar_netload_model_comparison",
    "targets": TARGETS,
    "models": MODEL_NAMES,
    "device": str(DEVICE),
    "tcn_config": {"seq_len": SEQ_LEN, "hidden": 32, "n_layers": 3, "kernel_size": 3, "epochs": 30},
    "results": {t: {m: metrics_all[t][m] for m in MODEL_NAMES} for t in TARGETS},
}
with open(PROJECT_ROOT / "output" / "solar_netload_model_registry.json", "w") as f:
    json.dump(registry, f, indent=2, default=str)

print(f"\nFigure: output/figures/solar_netload_model_comparison.png")
print(f"Registry: output/solar_netload_model_registry.json")
print("\n[DONE]")
