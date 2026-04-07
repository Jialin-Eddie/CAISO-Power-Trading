"""Standalone Path 2 (TFT) Walk-Forward Script.

Runs Baseline LightGBM + TFT side-by-side over the same WF config used in
experiment_decomp3path.py. Reports RMSE, MAE, Direction%, DM test vs baseline.
GPU: RTX 4070 Laptop, precision=16-mixed, hidden_size=16, max_epochs=3.
"""
import sys
import json
import warnings
import logging
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import stats

warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning").setLevel(logging.ERROR)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# Constants (same as experiment_decomp3path.py)
# ---------------------------------------------------------------------------
LEAKY_COLS = ["Load", "Solar", "Wind", "NatGas", "Batteries", "Net_Load", "hour_x_solar"]

LGBM_PARAMS = {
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

# TFT hyperparameters (smaller for 17K dataset, fast training)
TFT_HIDDEN_SIZE = 16
TFT_N_HEAD = 4
TFT_MAX_ENCODER_LENGTH = 168
TFT_MAX_PREDICTION_LENGTH = 24
TFT_BATCH_SIZE = 256
TFT_MAX_EPOCHS = 5
TFT_DROPOUT = 0.1
# Use only last N rows of training data for TFT to keep training fast.
# TFT only needs encoder context (168h) + a few recent weeks of sequences.
# 2000 rows = ~83 days — far more than sufficient context.
TFT_TRAIN_WINDOW = 2000

KNOWN_FUTURE_COLS = [
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "month_sin", "month_cos", "is_weekend", "is_peak",
]

HIST_ONLY_COLS = [
    "LMP_lag1", "LMP_lag2", "LMP_lag24", "LMP_lag168",
    "LMP_diff1", "LMP_diff24", "LMP_roll24_mean", "LMP_roll24_std",
    "LMP_roll168_mean", "LMP_zscore",
    "Load_lag1", "Load_lag24", "Solar_lag1", "Net_Load_lag1",
    "Energy_lag1", "Congestion_lag1", "Loss_lag1",
]

OUT = PROJECT_ROOT / "output"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
print("=" * 70)
print("Path 2 (TFT) Standalone Walk-Forward")
print("=" * 70)

# Check GPU
import torch
torch.set_float32_matmul_precision("high")
GPU_AVAILABLE = torch.cuda.is_available()
if GPU_AVAILABLE:
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
else:
    print("ERROR: GPU not available. Exiting.")
    sys.exit(1)

# Check pytorch-forecasting
try:
    from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
    from pytorch_forecasting.data import GroupNormalizer
    from pytorch_forecasting.metrics import QuantileLoss
    import lightning.pytorch as pl
    print("pytorch-forecasting: OK")
except ImportError as e:
    print(f"ERROR: pytorch-forecasting import failed: {e}")
    sys.exit(1)

# Load data
df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "features.parquet")
WF_END = df.index.max()
print(f"Data: {df.index.min().date()} to {WF_END.date()} ({len(df)} hours)")
print(f"WF period: {WF_START.date()} to {WF_END.date()}")

FEATURE_COLS_BASE = [c for c in df.columns if c not in ["LMP", "is_spike"] + LEAKY_COLS]
print(f"Base features: {len(FEATURE_COLS_BASE)}")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def train_lgbm(X_train, y_train):
    val_split = int(len(X_train) * 0.9)
    X_tr, y_tr = X_train.iloc[:val_split], y_train.iloc[:val_split]
    X_vl, y_vl = X_train.iloc[val_split:], y_train.iloc[val_split:]
    dtrain = lgb.Dataset(X_tr, y_tr)
    dval = lgb.Dataset(X_vl, y_vl, reference=dtrain)
    model = lgb.train(
        LGBM_PARAMS, dtrain,
        num_boost_round=1000,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    return model


def compute_metrics(y_true, y_pred):
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt, yp = y_true[mask], y_pred[mask]
    errors = yt - yp
    rmse = np.sqrt(np.mean(errors**2))
    mae = np.mean(np.abs(errors))
    nz = yt != 0
    mape = np.mean(np.abs(errors[nz] / yt[nz])) * 100 if nz.sum() > 0 else np.nan
    dt = np.diff(yt)
    dp = np.diff(yp)
    direction = np.mean(np.sign(dt) == np.sign(dp)) * 100 if len(dt) > 0 else 0.0
    from scipy.stats import spearmanr
    ic = spearmanr(yt, yp)[0]
    return {"RMSE": rmse, "MAE": mae, "MAPE%": mape, "Direction%": direction, "IC": ic}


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
    gammas = [gamma_0]
    for lag in range(1, h):
        gamma_lag = np.mean((d[lag:] - d_bar) * (d[:-lag] - d_bar))
        gammas.append(gamma_lag)
    var_d = (gamma_0 + 2 * sum(gammas[1:])) / n
    if var_d <= 0:
        return np.nan, np.nan
    dm_stat = d_bar / np.sqrt(var_d)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_stat_corrected = dm_stat * hln
    p_val = 2 * (1 - stats.t.cdf(abs(dm_stat_corrected), df=n - 1))
    return dm_stat_corrected, p_val


def prepare_tft_dataset(train_df):
    tft_df = train_df.copy().reset_index()
    tft_df["group_id"] = "SP15"
    tft_df["time_idx"] = range(len(tft_df))

    known_future = [c for c in KNOWN_FUTURE_COLS if c in tft_df.columns]
    hist_only = [c for c in HIST_ONLY_COLS if c in tft_df.columns]

    tft_df["LMP"] = tft_df["LMP"].ffill().bfill().astype(float)
    for col in known_future + hist_only:
        tft_df[col] = tft_df[col].fillna(0.0).astype(float)

    dataset = TimeSeriesDataSet(
        tft_df,
        time_idx="time_idx",
        target="LMP",
        group_ids=["group_id"],
        max_encoder_length=TFT_MAX_ENCODER_LENGTH,
        max_prediction_length=TFT_MAX_PREDICTION_LENGTH,
        time_varying_known_reals=known_future,
        time_varying_unknown_reals=hist_only + ["LMP"],
        target_normalizer=GroupNormalizer(groups=["group_id"], transformation=None),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )
    return dataset


def train_tft(train_df, prev_state_dict=None):
    """Train TFT on a sliding window of recent training data.
    Uses only the last TFT_TRAIN_WINDOW rows to keep training fast.
    If prev_state_dict provided, warm-start from it.
    """
    try:
        # Use only recent window — TFT doesn't benefit from all 13K rows
        # with only 3-5 epochs; recent context is more relevant anyway.
        train_window = train_df.iloc[-TFT_TRAIN_WINDOW:].copy()
        dataset = prepare_tft_dataset(train_window)
        dataloader = dataset.to_dataloader(
            train=True, batch_size=TFT_BATCH_SIZE, num_workers=0, shuffle=False
        )

        tft = TemporalFusionTransformer.from_dataset(
            dataset,
            learning_rate=1e-3,
            hidden_size=TFT_HIDDEN_SIZE,
            attention_head_size=TFT_N_HEAD,
            dropout=TFT_DROPOUT,
            hidden_continuous_size=8,
            output_size=7,
            loss=QuantileLoss(),
            reduce_on_plateau_patience=3,
            log_interval=-1,
            log_val_interval=-1,
        )

        # Warm-start: load previous weights if architecture matches
        if prev_state_dict is not None:
            try:
                tft.load_state_dict(prev_state_dict, strict=False)
            except Exception:
                pass  # Silently ignore mismatch — architecture may differ slightly

        trainer = pl.Trainer(
            max_epochs=TFT_MAX_EPOCHS,
            accelerator="gpu",
            devices=1,
            precision="bf16-mixed",
            enable_progress_bar=False,
            enable_model_summary=False,
            logger=False,
            gradient_clip_val=0.1,
        )
        trainer.fit(tft, train_dataloaders=dataloader)
        return tft, dataset
    except Exception as e:
        print(f"    [TFT] Training failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def predict_tft(tft_model, tft_dataset, train_df, test_df):
    try:
        known_future = [c for c in KNOWN_FUTURE_COLS if c in test_df.columns]
        hist_only = [c for c in HIST_ONLY_COLS if c in test_df.columns]

        context_df = train_df.iloc[-TFT_MAX_ENCODER_LENGTH:].copy()
        combined = pd.concat([context_df, test_df])
        combined_reset = combined.reset_index()
        combined_reset["group_id"] = "SP15"
        combined_reset["time_idx"] = range(len(combined_reset))

        for col in known_future + hist_only:
            combined_reset[col] = combined_reset[col].fillna(0.0).astype(float)
        combined_reset["LMP"] = combined_reset["LMP"].fillna(0.0).astype(float)

        pred_dataset = TimeSeriesDataSet.from_dataset(
            tft_dataset, combined_reset, predict=True, stop_randomization=True
        )
        pred_loader = pred_dataset.to_dataloader(
            train=False, batch_size=TFT_BATCH_SIZE, num_workers=0
        )
        preds = tft_model.predict(pred_loader, return_index=True, return_decoder_lengths=True)
        pred_values = preds.output.numpy().flatten()
        return pred_values[:len(test_df)]
    except Exception as e:
        print(f"    [TFT] Prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return np.full(len(test_df), np.nan)


# ---------------------------------------------------------------------------
# Walk-forward loop
# ---------------------------------------------------------------------------
results = {
    "Baseline": {"times": [], "actuals": [], "preds": []},
    "Path2_TFT": {"times": [], "actuals": [], "preds": []},
}

current = WF_START
iteration = 0
n_iterations = int((WF_END - WF_START).days / RETRAIN_FREQ_DAYS) + 1
print(f"\nStarting walk-forward: ~{n_iterations} iterations expected")
print(f"TFT config: hidden={TFT_HIDDEN_SIZE}, epochs={TFT_MAX_EPOCHS}, batch={TFT_BATCH_SIZE}, precision=16-mixed\n")

tft_windows_ok = 0
tft_windows_failed = 0
prev_tft_state = None  # warm-start state dict
t_start = time.time()

while current < WF_END:
    forecast_end = min(current + pd.Timedelta(hours=FORECAST_HORIZON), WF_END)
    train_df = df[df.index < current].copy()
    test_df = df[(df.index >= current) & (df.index < forecast_end)].copy()

    if len(test_df) == 0 or len(train_df) < 200:
        current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
        continue

    actuals = test_df["LMP"].values
    times = list(test_df.index)

    # --- Baseline LightGBM ---
    X_tr = train_df[FEATURE_COLS_BASE].fillna(-999)
    y_tr = train_df["LMP"]
    X_te = test_df[FEATURE_COLS_BASE].fillna(-999)
    model_base = train_lgbm(X_tr, y_tr)
    pred_base = model_base.predict(X_te)

    # --- Path 2: TFT ---
    t0 = time.time()
    tft_model, tft_dataset = train_tft(train_df, prev_state_dict=prev_tft_state)
    t_train = time.time() - t0

    if tft_model is not None:
        pred_tft = predict_tft(tft_model, tft_dataset, train_df, test_df)
        if len(pred_tft) != len(test_df):
            pred_tft = np.full(len(test_df), np.nan)
            tft_windows_failed += 1
        else:
            tft_windows_ok += 1
            # Save state dict for warm-start next window
            try:
                prev_tft_state = {k: v.cpu().clone() for k, v in tft_model.state_dict().items()}
            except Exception:
                prev_tft_state = None
    else:
        pred_tft = np.full(len(test_df), np.nan)
        tft_windows_failed += 1
        prev_tft_state = None

    # --- Collect ---
    for path, preds in [("Baseline", pred_base), ("Path2_TFT", pred_tft)]:
        results[path]["times"].extend(times)
        results[path]["actuals"].extend(actuals.tolist())
        results[path]["preds"].extend(preds.tolist())

    elapsed = time.time() - t_start
    rmse_b = np.sqrt(np.mean((np.array(results["Baseline"]["actuals"]) - np.array(results["Baseline"]["preds"]))**2))
    tft_arr = np.array(results["Path2_TFT"]["preds"])
    act_arr = np.array(results["Path2_TFT"]["actuals"])
    rmse_t = np.sqrt(np.nanmean((act_arr - tft_arr)**2))
    tft_ok_str = f"TFT_RMSE={rmse_t:.3f}" if tft_windows_ok > 0 else "TFT=N/A"
    print(
        f"  [{iteration:3d}] {current.date()} | train={len(train_df):,} | "
        f"Base={rmse_b:.3f} | {tft_ok_str} | TFT_train={t_train:.1f}s | elapsed={elapsed/60:.1f}m"
    )

    current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
    iteration += 1

total_time = time.time() - t_start
print(f"\nWalk-forward complete: {iteration} iters, {total_time/60:.1f} min total")
print(f"TFT windows: {tft_windows_ok} OK, {tft_windows_failed} failed")

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("RESULTS SUMMARY")
print("=" * 70)
print(f"\n{'Path':<22} {'RMSE':>7} {'MAE':>7} {'MAPE%':>7} {'Dir%':>7} {'IC':>7}")
print("-" * 60)

metrics_all = {}
for path in ["Baseline", "Path2_TFT"]:
    arr_a = np.array(results[path]["actuals"])
    arr_p = np.array(results[path]["preds"])
    mask = ~np.isnan(arr_p)
    if mask.sum() < 10:
        print(f"  {path:<20}  (insufficient predictions)")
        metrics_all[path] = {}
        continue
    m = compute_metrics(arr_a, arr_p)
    metrics_all[path] = m
    print(f"  {path:<20} {m['RMSE']:7.3f} {m['MAE']:7.3f} {m['MAPE%']:7.2f} {m['Direction%']:6.1f}%  {m['IC']:6.4f}")

# DM test
print("\n--- Diebold-Mariano Test (TFT vs Baseline) ---")
e_base = np.array(results["Baseline"]["actuals"]) - np.array(results["Baseline"]["preds"])
e_tft = np.array(results["Path2_TFT"]["actuals"]) - np.array(results["Path2_TFT"]["preds"])
dm_stat, p_val = dm_test(e_base, e_tft)
if np.isnan(dm_stat):
    print("  Insufficient data for DM test")
elif p_val < 0.05 and dm_stat > 0:
    conclusion = "** TFT significantly BETTER **"
elif p_val < 0.05 and dm_stat < 0:
    conclusion = "** TFT significantly WORSE **"
else:
    conclusion = "no significant difference"
dm_s = f"{dm_stat:.3f}" if not np.isnan(dm_stat) else "N/A"
dm_p = f"{p_val:.4f}" if not np.isnan(p_val) else "N/A"
print(f"  DM-stat={dm_s}, p={dm_p} → {conclusion}")

# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------
result_rows = []
for path in ["Baseline", "Path2_TFT"]:
    for t, a, p in zip(results[path]["times"], results[path]["actuals"], results[path]["preds"]):
        result_rows.append({"Time": t, "Path": path, "Actual": a, "Predicted": p})
result_df = pd.DataFrame(result_rows)
out_csv = OUT / "path2_tft_results.csv"
result_df.to_csv(out_csv, index=False)
print(f"\nResults saved: {out_csv}")

# Save metrics JSON
out_json = OUT / "path2_tft_metrics.json"
summary = {
    "run_date": str(pd.Timestamp.now()),
    "wf_config": {
        "start": str(WF_START.date()),
        "end": str(WF_END.date()),
        "retrain_days": RETRAIN_FREQ_DAYS,
        "horizon_hours": FORECAST_HORIZON,
        "n_iterations": iteration,
    },
    "tft_hyperparams": {
        "hidden_size": TFT_HIDDEN_SIZE,
        "n_head": TFT_N_HEAD,
        "max_encoder_length": TFT_MAX_ENCODER_LENGTH,
        "batch_size": TFT_BATCH_SIZE,
        "max_epochs": TFT_MAX_EPOCHS,
        "precision": "bf16-mixed",
        "accelerator": "gpu",
        "warm_start": True,
        "train_window_rows": TFT_TRAIN_WINDOW,
    },
    "windows": {"ok": tft_windows_ok, "failed": tft_windows_failed},
    "total_time_minutes": round(total_time / 60, 1),
    "metrics": {k: {mk: (round(mv, 4) if not np.isnan(mv) else None) for mk, mv in v.items()} for k, v in metrics_all.items() if v},
    "dm_test": {"stat": round(float(dm_stat), 4) if not np.isnan(dm_stat) else None, "p_value": round(float(p_val), 4) if not np.isnan(p_val) else None},
    "baseline_rmse_reference": 1.057,
    "path3_errstack_rmse_reference": 1.004,
}
with open(out_json, "w") as f:
    json.dump(summary, f, indent=2)
print(f"Metrics saved: {out_json}")

# Final summary
print("\n" + "=" * 70)
print("FINAL COMPARISON")
print("=" * 70)
if "Baseline" in metrics_all and metrics_all["Baseline"]:
    print(f"  Baseline (this run):        RMSE = {metrics_all['Baseline']['RMSE']:.3f}")
if "Path2_TFT" in metrics_all and metrics_all["Path2_TFT"]:
    print(f"  Path2 TFT:                  RMSE = {metrics_all['Path2_TFT']['RMSE']:.3f}")
print(f"  Baseline (prev reference):  RMSE = 1.057")
print(f"  Path3 ErrStack (reference): RMSE = 1.004")
print("=" * 70)
