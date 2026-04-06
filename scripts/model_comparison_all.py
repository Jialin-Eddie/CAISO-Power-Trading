"""All 6 models walk-forward comparison with IC analysis.

Models: Ridge, LightGBM, MLP, LSTM, TCN, Transformer
Strict no-lookahead-bias: fair features only, time-based walk-forward splits.
"""
import sys, os, warnings, time
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ["PYTHONUNBUFFERED"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import lightgbm as lgb
from evaluation.evaluate import get_fair_features, walk_forward_splits, compute_metrics, compute_daily_ic
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

print("=" * 70, flush=True)
print("6-Model Walk-Forward Comparison (No Lookahead Bias)", flush=True)
print("=" * 70, flush=True)

df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "features.parquet")
FEAT_COLS = get_fair_features(df)
TARGET = "LMP"
SEQ_LEN = 24
print(f"Features: {len(FEAT_COLS)}, Rows: {len(df)}", flush=True)

splits = list(walk_forward_splits(df, retrain_days=7, horizon_hours=24))
print(f"Walk-forward windows: {len(splits)}\n", flush=True)

class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d,128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128,64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64,32), nn.ReLU(), nn.Linear(32,1))
    def forward(self, x): return self.net(x).squeeze(-1)

class LSTMNet(nn.Module):
    def __init__(self, d, h=64, nl=2):
        super().__init__()
        self.lstm = nn.LSTM(d, h, num_layers=nl, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(h,32), nn.ReLU(), nn.Linear(32,1))
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:,-1,:]).squeeze(-1)

class CausalConv1d(nn.Module):
    def __init__(self, inc, outc, k, d):
        super().__init__()
        self.pad = (k-1)*d
        self.conv = nn.Conv1d(inc, outc, k, dilation=d, padding=self.pad)
        self.bn = nn.BatchNorm1d(outc)
    def forward(self, x):
        return torch.relu(self.bn(self.conv(x)[:,:,:x.size(2)]))

class TCN(nn.Module):
    def __init__(self, d, chs=[64,64,32], k=3):
        super().__init__()
        layers = []
        inc = d
        for i, oc in enumerate(chs):
            layers.append(CausalConv1d(inc, oc, k, 2**i))
            inc = oc
        self.tcn = nn.Sequential(*layers)
        self.fc = nn.Linear(chs[-1], 1)
    def forward(self, x):
        x = x.transpose(1,2)
        return self.fc(self.tcn(x)[:,:,-1]).squeeze(-1)

class TransformerNet(nn.Module):
    def __init__(self, d, dm=64, nh=4, nl=2):
        super().__init__()
        self.proj = nn.Linear(d, dm)
        self.pe = nn.Parameter(torch.randn(1, SEQ_LEN, dm)*0.1)
        el = nn.TransformerEncoderLayer(dm, nh, 128, 0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(el, nl)
        self.fc = nn.Sequential(nn.Linear(dm,32), nn.ReLU(), nn.Linear(32,1))
    def forward(self, x):
        x = self.proj(x) + self.pe[:,:x.size(1),:]
        return self.fc(self.enc(x)[:,-1,:]).squeeze(-1)

def train_torch(model, X_tr, y_tr, X_vl, y_vl, epochs=50, bs=256, lr=1e-3, pat=5):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.MSELoss()
    ds = TensorDataset(torch.FloatTensor(X_tr), torch.FloatTensor(y_tr))
    dl = DataLoader(ds, batch_size=bs, shuffle=True)
    Xv, yv = torch.FloatTensor(X_vl), torch.FloatTensor(y_vl)
    best_loss, best_st, wait = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in dl:
            opt.zero_grad(); crit(model(xb), yb).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = crit(model(Xv), yv).item()
        if vl < best_loss:
            best_loss = vl; best_st = {k:v.clone() for k,v in model.state_dict().items()}; wait = 0
        else:
            wait += 1
            if wait >= pat: break
    if best_st: model.load_state_dict(best_st)
    return model

def make_sequences(X, y, seq_len=SEQ_LEN):
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i-seq_len:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)

all_results = {}

for model_name in ["Ridge", "LightGBM", "MLP", "LSTM", "TCN", "Transformer"]:
    t0 = time.time()
    print(f"\n{'='*50}", flush=True)
    print(f"Training: {model_name}", flush=True)
    print(f"{'='*50}", flush=True)
    preds_list, actuals_list, times_list = [], [], []
    is_seq = model_name in ("LSTM", "TCN", "Transformer")

    for i, (train_df, test_df) in enumerate(splits):
        scaler = StandardScaler()
        Xtr_raw = train_df[FEAT_COLS].fillna(0).values
        ytr_raw = train_df[TARGET].values
        Xte_raw = test_df[FEAT_COLS].fillna(0).values
        yte_raw = test_df[TARGET].values

        if model_name == "Ridge":
            Xtr_s = scaler.fit_transform(Xtr_raw)
            Xte_s = scaler.transform(Xte_raw)
            m = Ridge(alpha=1.0).fit(Xtr_s, ytr_raw)
            preds = m.predict(Xte_s)

        elif model_name == "LightGBM":
            Xtr_f = train_df[FEAT_COLS].fillna(-999).values
            Xte_f = test_df[FEAT_COLS].fillna(-999).values
            sp = int(len(Xtr_f)*0.9)
            dt = lgb.Dataset(Xtr_f[:sp], ytr_raw[:sp])
            dv = lgb.Dataset(Xtr_f[sp:], ytr_raw[sp:], reference=dt)
            params = {"objective":"regression","metric":"rmse","learning_rate":0.05,"num_leaves":63,"max_depth":8,"subsample":0.8,"colsample_bytree":0.8,"reg_alpha":0.1,"reg_lambda":1.0,"verbose":-1,"n_jobs":-1}
            m = lgb.train(params, dt, 1000, valid_sets=[dv], callbacks=[lgb.early_stopping(30, verbose=False)])
            preds = m.predict(Xte_f)

        elif model_name == "MLP":
            Xtr_s = scaler.fit_transform(Xtr_raw)
            Xte_s = scaler.transform(Xte_raw)
            sp = int(len(Xtr_s)*0.9)
            m = train_torch(MLP(len(FEAT_COLS)), Xtr_s[:sp], ytr_raw[:sp], Xtr_s[sp:], ytr_raw[sp:])
            m.eval()
            with torch.no_grad(): preds = m(torch.FloatTensor(Xte_s)).numpy()

        else:
            all_raw = np.vstack([Xtr_raw, Xte_raw])
            all_y = np.concatenate([ytr_raw, yte_raw])
            scaler.fit(Xtr_raw)
            all_scaled = scaler.transform(all_raw)
            Xs, ys = make_sequences(all_scaled, all_y, SEQ_LEN)
            n_train = len(ytr_raw) - SEQ_LEN
            if n_train < 100:
                preds = np.full(len(yte_raw), np.mean(ytr_raw))
            else:
                Xtr_seq, ytr_seq = Xs[:n_train], ys[:n_train]
                Xte_seq = Xs[n_train:n_train+len(yte_raw)]
                yte_seq = ys[n_train:n_train+len(yte_raw)]
                sp = int(len(Xtr_seq)*0.9)
                if model_name == "LSTM":
                    net = LSTMNet(len(FEAT_COLS))
                elif model_name == "TCN":
                    net = TCN(len(FEAT_COLS))
                else:
                    net = TransformerNet(len(FEAT_COLS))
                net = train_torch(net, Xtr_seq[:sp], ytr_seq[:sp], Xtr_seq[sp:], ytr_seq[sp:], epochs=30, bs=128, pat=5)
                net.eval()
                with torch.no_grad():
                    preds = net(torch.FloatTensor(Xte_seq)).numpy()
                if len(preds) < len(yte_raw):
                    pad = np.full(len(yte_raw) - len(preds), np.mean(ytr_raw))
                    preds = np.concatenate([pad, preds])

        preds_list.extend(preds[:len(yte_raw)])
        actuals_list.extend(yte_raw[:len(preds)])
        times_list.extend(test_df.index[:len(preds)])

        if (i+1) % 10 == 0:
            print(f"  Window {i+1}/{len(splits)}", flush=True)

    res_df = pd.DataFrame({"Actual": actuals_list, "Predicted": preds_list}, index=times_list)
    elapsed = time.time() - t0
    metrics = compute_metrics(res_df["Actual"].values, res_df["Predicted"].values)
    dic = compute_daily_ic(res_df)
    dic_mean = dic["IC"].mean() if len(dic) > 0 else np.nan

    print(f"\n  {model_name} ({elapsed:.1f}s):", flush=True)
    print(f"    RMSE={metrics['RMSE']:.4f}  MAE={metrics['MAE']:.4f}  IC={metrics['IC']:.4f}  DailyIC={dic_mean:.4f}  Dir={metrics['Direction%']:.1f}%", flush=True)

    res_df.to_parquet(PROJECT_ROOT / "data" / "processed" / f"preds_{model_name.lower()}.parquet")
    all_results[model_name] = {**metrics, "DailyIC": dic_mean, "Time_s": elapsed}

print("\n\n" + "=" * 90, flush=True)
print("FINAL MODEL COMPARISON TABLE", flush=True)
print("=" * 90, flush=True)
print(f"  {'Model':15s} | {'RMSE':>8s} | {'MAE':>8s} | {'IC':>8s} | {'DailyIC':>8s} | {'Dir%':>6s} | {'Time':>6s}", flush=True)
print(f"  {'-'*15} | {'-'*8} | {'-'*8} | {'-'*8} | {'-'*8} | {'-'*6} | {'-'*6}", flush=True)
for name in ["Ridge", "LightGBM", "MLP", "LSTM", "TCN", "Transformer"]:
    r = all_results[name]
    print(f"  {name:15s} | {r['RMSE']:8.4f} | {r['MAE']:8.4f} | {r['IC']:8.4f} | {r['DailyIC']:8.4f} | {r['Direction%']:5.1f}% | {r['Time_s']:5.1f}s", flush=True)

FIG = PROJECT_ROOT / "output" / "figures"
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
names = list(all_results.keys())
ics = [all_results[n]["IC"] for n in names]
daily_ics = [all_results[n]["DailyIC"] for n in names]
rmses = [all_results[n]["RMSE"] for n in names]
colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336", "#9C27B0", "#00BCD4"]

ax = axes[0]
ax.bar(names, ics, color=colors, edgecolor="k", alpha=0.8)
ax.set_ylabel("IC (Spearman)")
ax.set_title("Overall IC by Model")
ax.set_ylim(min(0, min(ics)-0.05), 1.05)
ax.tick_params(axis="x", rotation=30)
ax.grid(True, alpha=0.3, axis="y")

ax = axes[1]
ax.bar(names, daily_ics, color=colors, edgecolor="k", alpha=0.8)
ax.set_ylabel("Mean Daily IC")
ax.set_title("Daily IC by Model")
ax.set_ylim(min(0, min(daily_ics)-0.05), 1.05)
ax.tick_params(axis="x", rotation=30)
ax.grid(True, alpha=0.3, axis="y")

ax = axes[2]
ax.bar(names, rmses, color=colors, edgecolor="k", alpha=0.8)
ax.set_ylabel("RMSE ($/MWh)")
ax.set_title("RMSE by Model")
ax.tick_params(axis="x", rotation=30)
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(FIG / "model_comparison_6models.png", dpi=150)
plt.close()

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for idx, name in enumerate(names):
    ax = axes[idx//3][idx%3]
    pred_df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / f"preds_{name.lower()}.parquet")
    dic = compute_daily_ic(pred_df)
    if len(dic) > 0:
        ax.bar(dic.index, dic["IC"].values, color=colors[idx], alpha=0.7, width=2)
        ax.axhline(dic["IC"].mean(), color="k", linestyle="--", linewidth=1)
        ax.set_title(f"{name} (mean IC={dic['IC'].mean():.4f})")
    else:
        ax.set_title(f"{name} (no daily IC)")
    ax.set_ylim(-0.5, 1.1)
    ax.set_ylabel("Daily IC")
    ax.grid(True, alpha=0.3, axis="y")
    ax.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig(FIG / "model_comparison_daily_ic.png", dpi=150)
plt.close()

OUT = PROJECT_ROOT / "output"
report = "# 6-Model IC Comparison Report\n\n"
report += "## Walk-Forward Setup\n"
report += f"- Windows: {len(splits)}, retrain every 7 days, predict 24h\n"
report += f"- Features: {len(FEAT_COLS)} (strict no-lookahead-bias)\n"
report += f"- Period: 2025-10-01 to {df.index.max().date()}\n\n"
report += "## Results\n\n"
report += f"| Model | RMSE | MAE | IC | Daily IC | Direction% | Time |\n"
report += f"|-------|------|-----|-----|----------|------------|------|\n"
for name in names:
    r = all_results[name]
    report += f"| {name} | {r['RMSE']:.4f} | {r['MAE']:.4f} | {r['IC']:.4f} | {r['DailyIC']:.4f} | {r['Direction%']:.1f}% | {r['Time_s']:.1f}s |\n"
report += "\n## Key Findings\n\n"
best_ic = max(names, key=lambda n: all_results[n]["IC"])
best_rmse = min(names, key=lambda n: all_results[n]["RMSE"])
report += f"- Best IC: **{best_ic}** ({all_results[best_ic]['IC']:.4f})\n"
report += f"- Best RMSE: **{best_rmse}** ({all_results[best_rmse]['RMSE']:.4f})\n"

with open(OUT / "model_comparison_6models.md", "w", encoding="utf-8") as f:
    f.write(report)

print(f"\nFigures: output/figures/model_comparison_*.png", flush=True)
print(f"Report: output/model_comparison_6models.md", flush=True)
print("\n[DONE]", flush=True)
