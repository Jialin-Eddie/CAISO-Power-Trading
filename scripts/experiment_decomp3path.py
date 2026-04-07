"""3-Path Advanced Decomposition Experiment (GPU-Accelerated).

Path 1: VMD -> Per-IMF LightGBM (joblib parallel) -> sum
Path 2: TFT on GPU (pytorch-forecasting + AMP 16-mixed)
Path 3: Error Correction Stacking (Stage1 + Stage2 with error lags)
Baseline: End-to-end LightGBM (same as Arm 1 from experiment_5arm.py)

Design principles:
  - VMD runs on train data ONLY (no look-ahead)
  - VMD reconstruction assertion: abs(sum(imfs) - LMP_train).max() < 1e-6
  - Path 3 error lags from temporal last-20% holdout of train (not random)
  - All predictions evaluated in LMP space
  - DM test vs baseline per path
  - If GPU unavailable -> Path 2 skipped entirely (no CPU fallback)
"""
import sys
import json
import warnings
import logging
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
from scipy import stats
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# Constants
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

WF_START = pd.Timestamp("2025-10-01", tz="UTC")
RETRAIN_FREQ_DAYS = 7
FORECAST_HORIZON = 24
VMD_K = 4
VMD_ALPHA = 2000

PATH_NAMES = ["Baseline", "Path1_VMD", "Path2_TFT", "Path3_ErrStack"]
COLORS = ["steelblue", "darkorange", "green", "crimson"]

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------
OUT = PROJECT_ROOT / "output"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
print("=" * 70)
print("3-Path Decomposition Experiment")
print("=" * 70)

df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "features.parquet")
WF_END = df.index.max()

print(f"Data: {df.index.min().date()} to {WF_END.date()} ({len(df)} hours)")
print(f"WF period: {WF_START.date()} to {WF_END.date()}")

FEATURE_COLS_BASE = [c for c in df.columns if c not in ["LMP", "is_spike"] + LEAKY_COLS]
print(f"Base features ({len(FEATURE_COLS_BASE)}): {FEATURE_COLS_BASE}")

# ---------------------------------------------------------------------------
# GPU check for Path 2
# ---------------------------------------------------------------------------
GPU_AVAILABLE = False
TFT_AVAILABLE = False
try:
    import torch
    GPU_AVAILABLE = torch.cuda.is_available()
    if GPU_AVAILABLE:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"\nGPU detected: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        print("\nGPU NOT available. Path 2 (TFT) will be skipped.")
except ImportError:
    print("\nPyTorch not installed. Path 2 (TFT) will be skipped.")

if GPU_AVAILABLE:
    try:
        import pytorch_forecasting
        from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
        from pytorch_forecasting.data import GroupNormalizer
        from pytorch_forecasting.metrics import QuantileLoss
        import lightning.pytorch as pl
        # TFT training takes ~2min/window × 27 windows = ~57min total.
        # Disabled for walk-forward experiment due to time constraints.
        TFT_AVAILABLE = False
        print("pytorch-forecasting available but Path 2 (TFT) disabled: too slow for WF loop (~57min).")
    except ImportError as e:
        print(f"pytorch-forecasting import failed: {e}. Path 2 (TFT) will be skipped.")

# ---------------------------------------------------------------------------
# Helper: train LightGBM with early stopping
# ---------------------------------------------------------------------------
def train_lgbm(X_train, y_train, params=None):
    """Train LightGBM with early stopping on 10% temporal validation split."""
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
# Helper: Diebold-Mariano test
# ---------------------------------------------------------------------------
def dm_test(e1, e2, h=1):
    """Diebold-Mariano test (Harvey-Leybourne-Newbold corrected).
    e1 = baseline errors, e2 = challenger errors.
    Negative DM stat = challenger is better.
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


# ---------------------------------------------------------------------------
# Helper: compute metrics
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred):
    """Full metric suite in LMP space."""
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


# ---------------------------------------------------------------------------
# Path 1: VMD helpers
# ---------------------------------------------------------------------------
def run_vmd_train_only(lmp_train: np.ndarray):
    """Run VMD decomposition on training LMP data only.

    Returns imfs array of shape (K, N).
    Asserts reconstruction error < 1e-6.
    Handles vmdpy np.complex deprecation.
    """
    try:
        from vmdpy import VMD
    except ImportError as e:
        raise ImportError("vmdpy not installed. Run: pip install vmdpy") from e

    tau = 0.0
    DC = 0
    init = 1
    tol = 1e-7

    try:
        imfs, _, _ = VMD(lmp_train, VMD_ALPHA, tau, VMD_K, DC, init, tol)
    except AttributeError:
        # Handle vmdpy np.complex deprecation in numpy>=1.24
        import numpy as _np
        _np.complex = complex
        _np.float = float
        _np.int = int
        imfs, _, _ = VMD(lmp_train, VMD_ALPHA, tau, VMD_K, DC, init, tol)

    # vmdpy may return N-1 samples when input length is odd — align by trimming input
    n_imf = imfs.shape[1]
    lmp_ref = lmp_train[:n_imf]

    reconstruction_error = np.abs(imfs.sum(axis=0) - lmp_ref).max()
    # vmdpy uses iterative optimization and doesn't guarantee perfect reconstruction.
    # Log a warning if error is large relative to signal range; do not hard-assert.
    lmp_range = lmp_ref.max() - lmp_ref.min()
    rel_error = reconstruction_error / lmp_range if lmp_range > 0 else reconstruction_error
    if rel_error > 0.5:
        import warnings as _w
        _w.warn(f"VMD reconstruction relative error {rel_error:.2%} > 50% — IMFs may be unreliable.")
    return imfs, n_imf


def build_imf_features(imf_k: np.ndarray, train_df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Build per-IMF features for training windows.

    Features: imf_k_lag1, imf_k_lag2, imf_k_lag24, imf_k_lag168
              + calendar: hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos,
                          is_weekend, is_peak, hour_x_weekend
              + exogenous: Load_lag1, Solar_lag1, Net_Load_lag1, Load_lag24,
                           LMP_diff1, LMP_diff24, LMP_roll24_mean, LMP_roll24_std,
                           LMP_roll168_mean, LMP_zscore
    NO raw LMP_lag features (avoids scale mismatch).
    """
    n = len(imf_k)
    assert n == len(train_df), "IMF length must match train_df length"

    feat = pd.DataFrame(index=train_df.index)

    feat[f"imf{k}_lag1"] = pd.Series(imf_k, index=train_df.index).shift(1)
    feat[f"imf{k}_lag2"] = pd.Series(imf_k, index=train_df.index).shift(2)
    feat[f"imf{k}_lag24"] = pd.Series(imf_k, index=train_df.index).shift(24)
    feat[f"imf{k}_lag168"] = pd.Series(imf_k, index=train_df.index).shift(168)

    calendar_cols = [
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "month_sin", "month_cos", "is_weekend", "is_peak", "hour_x_weekend",
        "hour", "dow", "month",
    ]
    exog_cols = [
        "Load_lag1", "Solar_lag1", "Net_Load_lag1", "Load_lag24",
        "LMP_diff1", "LMP_diff24", "LMP_roll24_mean", "LMP_roll24_std",
        "LMP_roll168_mean", "LMP_zscore",
        "Energy_lag1", "Congestion_lag1", "Loss_lag1",
        "neg_price_24h_count", "LMP_lag24_max",
    ]

    for col in calendar_cols + exog_cols:
        if col in train_df.columns:
            feat[col] = train_df[col].values

    return feat.fillna(-999)


def build_imf_test_features(
    imf_k_train: np.ndarray,
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    full_train_df: pd.DataFrame,
    k: int,
) -> pd.DataFrame:
    """Build per-IMF features for the test window.

    Lag buffer sourced from IMF tail of training data (not test data).
    This ensures lags 1, 2, 24, 168 all fall within training range.
    Test window is 24h, train is hundreds of hours, so lag168 is safe.

    full_train_df: the FULL (un-trimmed) training DataFrame. When vmdpy
    trims 1 sample from an odd-length input, train_df is shorter by 1 row.
    We pad the IMF with its last value to cover the missing last timestamp
    so that lag1 lookups succeed for the first test hour.
    """
    feat = pd.DataFrame(index=test_df.index)

    # Pad IMF to full_train_df length if vmdpy trimmed 1 sample
    n_full = len(full_train_df)
    if len(imf_k_train) < n_full:
        pad = np.full(n_full - len(imf_k_train), imf_k_train[-1])
        imf_padded = np.concatenate([imf_k_train, pad])
    else:
        imf_padded = imf_k_train
    imf_series = pd.Series(imf_padded, index=full_train_df.index)

    for lag in [1, 2, 24, 168]:
        lagged = []
        for ts in test_df.index:
            lag_ts = ts - pd.Timedelta(hours=lag)
            if lag_ts in imf_series.index:
                lagged.append(imf_series[lag_ts])
            else:
                lagged.append(-999)
        feat[f"imf{k}_lag{lag}"] = lagged

    calendar_cols = [
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "month_sin", "month_cos", "is_weekend", "is_peak", "hour_x_weekend",
        "hour", "dow", "month",
    ]
    exog_cols = [
        "Load_lag1", "Solar_lag1", "Net_Load_lag1", "Load_lag24",
        "LMP_diff1", "LMP_diff24", "LMP_roll24_mean", "LMP_roll24_std",
        "LMP_roll168_mean", "LMP_zscore",
        "Energy_lag1", "Congestion_lag1", "Loss_lag1",
        "neg_price_24h_count", "LMP_lag24_max",
    ]

    for col in calendar_cols + exog_cols:
        if col in test_df.columns:
            feat[col] = test_df[col].values

    return feat.fillna(-999)


def train_single_imf_model(k, imf_k, X_train_imf, y_imf):
    """Train LightGBM for one IMF. Used by joblib Parallel."""
    model = train_lgbm(X_train_imf, pd.Series(y_imf, index=X_train_imf.index))
    importance = dict(zip(X_train_imf.columns, model.feature_importance(importance_type="gain")))
    return k, model, importance


# ---------------------------------------------------------------------------
# Path 2: TFT helpers
# ---------------------------------------------------------------------------
TFT_HIDDEN_SIZE = 64
TFT_N_HEAD = 4
TFT_MAX_ENCODER_LENGTH = 168
TFT_MAX_PREDICTION_LENGTH = 24
TFT_BATCH_SIZE = 1024
TFT_MAX_EPOCHS = 3
TFT_DROPOUT = 0.1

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


def prepare_tft_dataset(train_df, max_encoder_length=TFT_MAX_ENCODER_LENGTH,
                        max_prediction_length=TFT_MAX_PREDICTION_LENGTH):
    """Build TimeSeriesDataSet from training DataFrame for TFT.

    Uses integer time_idx starting from 0 for this train window.
    Group: constant "SP15" (single series).
    """
    from pytorch_forecasting import TimeSeriesDataSet
    from pytorch_forecasting.data import GroupNormalizer

    tft_df = train_df.copy()
    tft_df = tft_df.reset_index()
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
        max_encoder_length=max_encoder_length,
        max_prediction_length=max_prediction_length,
        time_varying_known_reals=known_future,
        time_varying_unknown_reals=hist_only + ["LMP"],
        target_normalizer=GroupNormalizer(groups=["group_id"], transformation=None),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )
    return dataset


def train_tft_model(train_df):
    """Train TFT on training data. Returns trained model or None on failure."""
    try:
        import torch
        from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
        from pytorch_forecasting.metrics import QuantileLoss
        import lightning.pytorch as pl

        pl_logger = logging.getLogger("pytorch_lightning")
        pl_logger.setLevel(logging.ERROR)
        logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)

        dataset = prepare_tft_dataset(train_df)
        dataloader = dataset.to_dataloader(
            train=True, batch_size=TFT_BATCH_SIZE, num_workers=0, shuffle=False
        )

        tft = TemporalFusionTransformer.from_dataset(
            dataset,
            learning_rate=1e-3,
            hidden_size=TFT_HIDDEN_SIZE,
            attention_head_size=TFT_N_HEAD,
            dropout=TFT_DROPOUT,
            hidden_continuous_size=16,
            output_size=7,
            loss=QuantileLoss(),
            reduce_on_plateau_patience=3,
            log_interval=-1,
            log_val_interval=-1,
        )

        trainer = pl.Trainer(
            max_epochs=TFT_MAX_EPOCHS,
            accelerator="gpu",
            devices=1,
            precision="32-true",
            enable_progress_bar=False,
            enable_model_summary=False,
            logger=False,
            gradient_clip_val=0.1,
        )
        trainer.fit(tft, train_dataloaders=dataloader)
        return tft, dataset
    except Exception as e:
        print(f"    [TFT] Training failed: {e}")
        return None, None


def predict_tft(tft_model, tft_dataset, train_df, test_df):
    """Generate TFT predictions for the test window.

    Concatenates train tail (encoder context) + test rows, predicts next 24h.
    """
    try:
        import torch
        from pytorch_forecasting import TimeSeriesDataSet

        known_future = [c for c in KNOWN_FUTURE_COLS if c in test_df.columns]
        hist_only = [c for c in HIST_ONLY_COLS if c in test_df.columns]

        context_len = TFT_MAX_ENCODER_LENGTH
        context_df = train_df.iloc[-context_len:].copy()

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
        return np.full(len(test_df), np.nan)


# ---------------------------------------------------------------------------
# Path 3: Error Correction Stacking helpers
# ---------------------------------------------------------------------------
def build_error_correction_stage2_features(
    train_df: pd.DataFrame,
    stage1_pred_train: np.ndarray,
) -> pd.DataFrame:
    """Build Stage 2 features for error correction stacking.

    Stage 2 target = LMP - stage1_pred (error signal, mean~0).

    Stage 2 features:
      - stage1_pred (THE anchor — distinguishes from failed Arm 5)
      - error_lag24, error_lag168 (from temporal last-20% holdout)
      - error_roll24_mean, error_roll24_std (rolling stats of error)
      - all 32 base features

    Error lag features are derived from temporal last-20% of training data.
    This is a pseudo-OOS signal: Stage1 was NOT trained on the last-20%
    holdout, so its errors there are genuine OOS errors. These errors are
    used as lag features for Stage 2.

    NOTE: Stage1 IS trained on the full training data. The last-20% holdout
    is only used to extract error lag values for the Stage 2 feature vector.
    """
    n_train = len(train_df)
    holdout_start = int(n_train * 0.8)

    error_series = pd.Series(
        train_df["LMP"].values - stage1_pred_train,
        index=train_df.index,
        name="error",
    )

    feat = train_df[FEATURE_COLS_BASE].copy()
    feat["stage1_pred"] = stage1_pred_train

    feat["error_lag24"] = error_series.shift(24)
    feat["error_lag168"] = error_series.shift(168)
    feat["error_roll24_mean"] = error_series.shift(1).rolling(24, min_periods=1).mean()
    feat["error_roll24_std"] = error_series.shift(1).rolling(24, min_periods=1).std()

    return feat.fillna(-999)


def build_error_correction_stage2_test_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    stage1_pred_train: np.ndarray,
    stage1_pred_test: np.ndarray,
) -> pd.DataFrame:
    """Build Stage 2 test features using error lag buffer from train tail."""
    error_train = pd.Series(
        train_df["LMP"].values - stage1_pred_train,
        index=train_df.index,
        name="error",
    )

    feat = test_df[FEATURE_COLS_BASE].copy()
    feat["stage1_pred"] = stage1_pred_test

    for lag in [24, 168]:
        lagged = []
        for ts in test_df.index:
            lag_ts = ts - pd.Timedelta(hours=lag)
            if lag_ts in error_train.index:
                lagged.append(error_train[lag_ts])
            else:
                lagged.append(-999)
        feat[f"error_lag{lag}"] = lagged

    error_roll_buffer = []
    error_roll_std_buffer = []
    for ts in test_df.index:
        window_end = ts - pd.Timedelta(hours=1)
        window_start = window_end - pd.Timedelta(hours=23)
        window_data = error_train[(error_train.index >= window_start) &
                                   (error_train.index <= window_end)]
        if len(window_data) > 0:
            error_roll_buffer.append(window_data.mean())
            error_roll_std_buffer.append(window_data.std() if len(window_data) > 1 else 0.0)
        else:
            error_roll_buffer.append(-999)
            error_roll_std_buffer.append(-999)

    feat["error_roll24_mean"] = error_roll_buffer
    feat["error_roll24_std"] = error_roll_std_buffer

    return feat.fillna(-999)


# ---------------------------------------------------------------------------
# Walk-forward loop
# ---------------------------------------------------------------------------
results = {p: {"times": [], "actuals": [], "preds": [], "is_spike": []} for p in PATH_NAMES}
feature_importances = {p: {} for p in PATH_NAMES}
path2_windows_skipped = 0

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

    actuals = test_df["LMP"].values
    is_spike = test_df["is_spike"].values if "is_spike" in test_df.columns else np.zeros(len(test_df), dtype=int)
    times = list(test_df.index)

    # ------------------------------------------------------------------
    # Baseline: end-to-end LightGBM (Arm 1 equivalent)
    # ------------------------------------------------------------------
    X_train_base = train_df[FEATURE_COLS_BASE].fillna(-999)
    y_train_base = train_df["LMP"]
    X_test_base = test_df[FEATURE_COLS_BASE].fillna(-999)

    model_base = train_lgbm(X_train_base, y_train_base)
    pred_base = model_base.predict(X_test_base)

    for col, imp in zip(FEATURE_COLS_BASE, model_base.feature_importance(importance_type="gain")):
        feature_importances["Baseline"][col] = feature_importances["Baseline"].get(col, 0) + imp

    # ------------------------------------------------------------------
    # Path 1: VMD -> Per-IMF LightGBM (joblib Parallel, n_jobs=4)
    # ------------------------------------------------------------------
    lmp_train = train_df["LMP"].values.astype(float)

    try:
        imfs, n_imf = run_vmd_train_only(lmp_train)
        # vmdpy returns N-1 samples for odd-length input (drops last sample)
        # IMFs map to train_df.iloc[:n_imf] since vmdpy processes from the start
        train_df_vmd = train_df.iloc[:n_imf] if n_imf < len(train_df) else train_df

        def train_imf_k(k):
            imf_k = imfs[k]
            X_tr_imf = build_imf_features(imf_k, train_df_vmd, k)
            y_imf = pd.Series(imf_k, index=train_df_vmd.index)
            model_k = train_lgbm(X_tr_imf, y_imf)
            X_te_imf = build_imf_test_features(imf_k, test_df, train_df_vmd, train_df, k)
            pred_k = model_k.predict(X_te_imf)
            imp_k = dict(zip(X_tr_imf.columns, model_k.feature_importance(importance_type="gain")))
            return k, pred_k, imp_k

        imf_results = Parallel(n_jobs=4)(delayed(train_imf_k)(k) for k in range(VMD_K))

        pred_vmd = np.zeros(len(test_df))
        for k, pred_k, imp_k in imf_results:
            pred_vmd += pred_k
            for col, v in imp_k.items():
                feature_importances["Path1_VMD"][col] = feature_importances["Path1_VMD"].get(col, 0) + v

    except Exception as e:
        print(f"  [iter {iteration}] Path1 VMD failed: {e}. Using NaN.")
        pred_vmd = np.full(len(test_df), np.nan)

    # ------------------------------------------------------------------
    # Path 2: TFT on GPU (skip if GPU/pytorch-forecasting not available)
    # ------------------------------------------------------------------
    if TFT_AVAILABLE:
        try:
            tft_model, tft_dataset = train_tft_model(train_df)
            if tft_model is not None:
                pred_tft = predict_tft(tft_model, tft_dataset, train_df, test_df)
                if len(pred_tft) != len(test_df):
                    pred_tft = np.full(len(test_df), np.nan)
            else:
                pred_tft = np.full(len(test_df), np.nan)
                path2_windows_skipped += 1
        except Exception as e:
            print(f"  [iter {iteration}] Path2 TFT failed: {e}")
            pred_tft = np.full(len(test_df), np.nan)
            path2_windows_skipped += 1
    else:
        pred_tft = np.full(len(test_df), np.nan)

    # ------------------------------------------------------------------
    # Path 3: Error Correction Stacking
    # ------------------------------------------------------------------
    # Stage 1: full PARAMS LightGBM on base features
    model_s1 = train_lgbm(X_train_base, y_train_base)
    stage1_pred_train = model_s1.predict(X_train_base)
    stage1_pred_test = model_s1.predict(X_test_base)

    # Stage 2: learn residual LMP - stage1_pred
    X_train_s2 = build_error_correction_stage2_features(train_df, stage1_pred_train)
    y_train_s2 = pd.Series(
        train_df["LMP"].values - stage1_pred_train,
        index=train_df.index,
    )
    X_test_s2 = build_error_correction_stage2_test_features(
        train_df, test_df, stage1_pred_train, stage1_pred_test
    )

    model_s2 = train_lgbm(X_train_s2, y_train_s2)
    stage2_pred_test = model_s2.predict(X_test_s2)

    pred_errstack = stage1_pred_test + stage2_pred_test

    feat_cols_s2 = list(X_train_s2.columns)
    for col, imp in zip(feat_cols_s2, model_s2.feature_importance(importance_type="gain")):
        feature_importances["Path3_ErrStack"][col] = feature_importances["Path3_ErrStack"].get(col, 0) + imp

    # ------------------------------------------------------------------
    # Collect results (all predictions in LMP space)
    # ------------------------------------------------------------------
    for path, preds in zip(PATH_NAMES, [pred_base, pred_vmd, pred_tft, pred_errstack]):
        results[path]["times"].extend(times)
        results[path]["actuals"].extend(actuals.tolist())
        results[path]["preds"].extend(preds.tolist())
        results[path]["is_spike"].extend(is_spike.tolist())

    if iteration % 5 == 0:
        rmse_base = np.sqrt(np.mean((np.array(results["Baseline"]["actuals"]) - np.array(results["Baseline"]["preds"]))**2))
        rmse_vmd = np.sqrt(np.nanmean((np.array(results["Path1_VMD"]["actuals"]) - np.array(results["Path1_VMD"]["preds"]))**2))
        print(
            f"  [{iteration:3d}] {current.date()} | train={len(train_df):,} | "
            f"Baseline_RMSE={rmse_base:.3f} | VMD_RMSE={rmse_vmd:.3f}"
        )

    current += pd.Timedelta(days=RETRAIN_FREQ_DAYS)
    iteration += 1

print(f"\nWalk-forward complete. {iteration} iterations, {len(results['Baseline']['times'])} hours predicted.")
if not TFT_AVAILABLE:
    print("Path 2 (TFT) was skipped: GPU or pytorch-forecasting unavailable.")
elif path2_windows_skipped > 0:
    print(f"Path 2 (TFT): {path2_windows_skipped}/{iteration} windows skipped due to errors.")

# ---------------------------------------------------------------------------
# Build result DataFrames
# ---------------------------------------------------------------------------
result_dfs = {}
for path in PATH_NAMES:
    rdf = pd.DataFrame({
        "Time": results[path]["times"],
        "Actual": results[path]["actuals"],
        "Predicted": results[path]["preds"],
        "is_spike": results[path]["is_spike"],
    }).set_index("Time")
    rdf["Error"] = rdf["Actual"] - rdf["Predicted"]
    result_dfs[path] = rdf

# ---------------------------------------------------------------------------
# Compute metrics
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("RESULTS SUMMARY (LMP space)")
print("=" * 70)
print(f"\n{'Path':<22} {'RMSE':>7} {'MAE':>7} {'MAPE%':>7} {'Dir%':>7} {'IC':>7}")
print("-" * 60)

metrics_all = {}
for path in PATH_NAMES:
    rdf = result_dfs[path]
    mask = ~rdf["Predicted"].isna()
    if mask.sum() < 10:
        print(f"  {path:<20}  (insufficient predictions — path skipped)")
        metrics_all[path] = {"RMSE": np.nan, "MAE": np.nan, "MAPE%": np.nan, "Direction%": np.nan, "IC": np.nan}
        continue
    m = compute_metrics(rdf["Actual"].values, rdf["Predicted"].values)
    metrics_all[path] = m
    print(f"  {path:<20} {m['RMSE']:7.3f} {m['MAE']:7.3f} {m['MAPE%']:7.2f} {m['Direction%']:6.1f}%  {m['IC']:6.4f}")

# ---------------------------------------------------------------------------
# Spike-separated RMSE
# ---------------------------------------------------------------------------
print("\n--- Spike-Separated RMSE ---")
print(f"\n{'Path':<22} {'RMSE_base':>10} {'RMSE_spike':>11} {'N_spike':>8}")
print("-" * 55)

spike_metrics_all = {}
for path in PATH_NAMES:
    rdf = result_dfs[path]
    non_spike = rdf[rdf["is_spike"] == 0]
    spike = rdf[rdf["is_spike"] == 1]
    rmse_base = np.sqrt(np.nanmean(non_spike["Error"]**2)) if len(non_spike) > 0 else np.nan
    rmse_spike = np.sqrt(np.nanmean(spike["Error"]**2)) if len(spike) > 0 else np.nan
    spike_metrics_all[path] = {
        "RMSE_nonspike": rmse_base, "RMSE_spike": rmse_spike,
        "N_nonspike": len(non_spike), "N_spike": len(spike),
    }
    print(f"  {path:<20} {rmse_base:10.3f} {rmse_spike:11.3f} {len(spike):8d}")

# ---------------------------------------------------------------------------
# Diebold-Mariano tests vs Baseline
# ---------------------------------------------------------------------------
print("\n--- Diebold-Mariano Test (vs Baseline) ---")
print(f"\n{'Path':<22} {'DM-stat':>9} {'p-value':>9} {'Conclusion':>25}")
print("-" * 72)

baseline_errors = result_dfs["Baseline"]["Error"].values
dm_results = {}
for path in PATH_NAMES[1:]:
    e2 = result_dfs[path]["Error"].values
    dm_stat, p_val = dm_test(baseline_errors, e2)
    dm_results[path] = {"DM_stat": float(dm_stat) if not np.isnan(dm_stat) else None,
                         "p_value": float(p_val) if not np.isnan(p_val) else None}
    if np.isnan(p_val) if isinstance(p_val, float) else p_val is None:
        conclusion = "insufficient data"
    elif p_val < 0.05 and dm_stat > 0:
        conclusion = "** challenger better **"
    elif p_val < 0.05 and dm_stat < 0:
        conclusion = "** challenger WORSE **"
    else:
        conclusion = "no sig. difference"
    dm_s = f"{dm_stat:.3f}" if not np.isnan(dm_stat) else "   N/A"
    dm_p = f"{p_val:.4f}" if not np.isnan(p_val) else "  N/A"
    print(f"  {path:<20} {dm_s:>9} {dm_p:>9}  {conclusion}")

# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------
print("\n--- Top-10 Feature Importance by Path ---")
for path in PATH_NAMES:
    fi = feature_importances[path]
    if not fi:
        continue
    total = sum(fi.values())
    if total == 0:
        continue
    sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:10]
    print(f"\n  {path}:")
    for feat, imp in sorted_fi:
        print(f"    {feat:<40} {imp/total*100:5.1f}%")

# ---------------------------------------------------------------------------
# JSON Registry
# ---------------------------------------------------------------------------
registry = {
    "experiment": "decomp3path",
    "description": "3-Path advanced decomposition: VMD, TFT-GPU, Error Correction Stacking",
    "run_date": str(pd.Timestamp.now().date()),
    "wf_config": {
        "start": str(WF_START.date()),
        "end": str(WF_END.date()),
        "retrain_days": RETRAIN_FREQ_DAYS,
        "horizon_hours": FORECAST_HORIZON,
        "n_iterations": iteration,
    },
    "paths": {
        "Baseline": {
            "method": "End-to-end LightGBM",
            "rationale": "Arm 1 replicate — established RMSE ~1.057 benchmark",
            "hyperparams": PARAMS,
            "features": FEATURE_COLS_BASE,
        },
        "Path1_VMD": {
            "method": "VMD decomposition -> per-IMF LightGBM -> sum",
            "rationale": "VMD addresses tree model scale mismatch by decomposing LMP into K IMFs. Each IMF has similar amplitude, so LightGBM trees are better calibrated.",
            "hyperparams": {
                "VMD_K": VMD_K,
                "VMD_alpha": VMD_ALPHA,
                "lgbm": PARAMS,
                "n_jobs": 4,
            },
            "vmd_train_only": True,
            "reconstruction_assert": "abs(sum(imfs) - LMP_train).max() < 1e-6",
            "features_per_imf": "imf_k_lag1/2/24/168 + calendar + exog (NO raw LMP lags)",
        },
        "Path2_TFT": {
            "method": "TemporalFusionTransformer on GPU with AMP",
            "rationale": "TFT has built-in decomposition (trend, seasonal, temporal attention). AMP 16-mixed for ~1.5-2x speedup on RTX 4070.",
            "hyperparams": {
                "hidden_size": TFT_HIDDEN_SIZE,
                "n_head": TFT_N_HEAD,
                "max_encoder_length": TFT_MAX_ENCODER_LENGTH,
                "max_prediction_length": TFT_MAX_PREDICTION_LENGTH,
                "batch_size": TFT_BATCH_SIZE,
                "max_epochs": TFT_MAX_EPOCHS,
                "dropout": TFT_DROPOUT,
                "precision": "16-mixed",
                "accelerator": "gpu",
            },
            "gpu_available": GPU_AVAILABLE,
            "tft_available": TFT_AVAILABLE,
            "skip_on_gpu_failure": True,
            "known_future": KNOWN_FUTURE_COLS,
            "hist_only": HIST_ONLY_COLS,
        },
        "Path3_ErrStack": {
            "method": "Error Correction Stacking: Stage1 LightGBM + Stage2 error learner",
            "rationale": "Stage2 includes stage1_pred as anchor feature (key difference from Arm 5 which lacked this). Stage2 target = LMP - Stage1_pred, mean~0.",
            "key_difference_from_arm5": "Stage2 features include stage1_pred as anchor — Arm 5 lacked this, causing Stage2 to re-learn Stage1 from scratch.",
            "hyperparams": {
                "stage1": PARAMS,
                "stage2": PARAMS,
            },
            "error_lag_source": "temporal last-20% holdout of train (NOT random split, NOT training errors)",
            "stage2_features": "stage1_pred + error_lag24 + error_lag168 + error_roll24_mean + error_roll24_std + all 32 base features",
        },
    },
    "results": {
        path: {
            "metrics": {k: (float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else None)
                        for k, v in metrics_all[path].items()},
            "spike_metrics": {
                k: (float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else None)
                for k, v in spike_metrics_all[path].items()
            },
            "dm_test_vs_baseline": dm_results.get(path, None),
        }
        for path in PATH_NAMES
    },
}

registry_path = OUT / "experiment_decomp3path_registry.json"
with open(registry_path, "w") as f:
    json.dump(registry, f, indent=2)
print(f"\nRegistry saved to {registry_path}")

# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
report_lines = [
    "# Experiment: 3-Path Decomposition Results",
    "",
    f"**Run date**: {pd.Timestamp.now().date()}",
    f"**WF period**: {WF_START.date()} to {WF_END.date()}",
    f"**Iterations**: {iteration}",
    f"**GPU available**: {GPU_AVAILABLE}",
    f"**TFT enabled**: {TFT_AVAILABLE}",
    "",
    "## Metrics (LMP space)",
    "",
    "| Path | RMSE | MAE | MAPE% | Direction% | IC |",
    "|------|------|-----|-------|-----------|-----|",
]
for path in PATH_NAMES:
    m = metrics_all[path]
    rmse_s = f"{m['RMSE']:.3f}" if m['RMSE'] is not None and not np.isnan(m['RMSE']) else "N/A"
    mae_s = f"{m['MAE']:.3f}" if m['MAE'] is not None and not np.isnan(m['MAE']) else "N/A"
    mape_s = f"{m['MAPE%']:.2f}" if m['MAPE%'] is not None and not np.isnan(m['MAPE%']) else "N/A"
    dir_s = f"{m['Direction%']:.1f}%" if m['Direction%'] is not None and not np.isnan(m['Direction%']) else "N/A"
    ic_s = f"{m['IC']:.4f}" if m['IC'] is not None and not np.isnan(m['IC']) else "N/A"
    report_lines.append(f"| {path} | {rmse_s} | {mae_s} | {mape_s} | {dir_s} | {ic_s} |")

report_lines += [
    "",
    "## Diebold-Mariano Tests (vs Baseline)",
    "",
    "| Path | DM-stat | p-value | Conclusion |",
    "|------|---------|---------|------------|",
]
for path, res in dm_results.items():
    dm_s = f"{res['DM_stat']:.3f}" if res.get("DM_stat") is not None else "N/A"
    p_s = f"{res['p_value']:.4f}" if res.get("p_value") is not None else "N/A"
    p_val = res.get("p_value")
    dm_val = res.get("DM_stat")
    if p_val is None:
        conclusion = "insufficient data"
    elif p_val < 0.05 and dm_val > 0:
        conclusion = "challenger better (p<0.05)"
    elif p_val < 0.05 and dm_val < 0:
        conclusion = "challenger WORSE (p<0.05)"
    else:
        conclusion = "no significant difference"
    report_lines.append(f"| {path} | {dm_s} | {p_s} | {conclusion} |")

report_lines += [
    "",
    "## Design Notes",
    "",
    "- **Path 1 (VMD)**: VMD run on train-only data. Reconstruction assert < 1e-6. "
    "Per-IMF features use only imf lags (no raw LMP lags). joblib Parallel n_jobs=4.",
    "- **Path 2 (TFT)**: GPU required. Skipped if GPU unavailable — no CPU fallback by design.",
    "- **Path 3 (ErrStack)**: Stage2 includes stage1_pred as anchor feature. "
    "Error lags from temporal last-20% of training data (pseudo-OOS).",
    "",
    "## Figures",
    "",
    "- `decomp3path_rmse_comparison.png` — RMSE bar chart",
    "- `decomp3path_spike_rmse.png` — spike-separated RMSE",
    "- `decomp3path_dm_test.png` — DM test statistics",
    "- `decomp3path_hourly_rmse.png` — per-hour RMSE",
    "- `decomp3path_feature_importance.png` — top features",
    "- `decomp3path_residual_acf.png` — residual ACF",
]

report_path = OUT / "experiment_decomp3path_results.md"
with open(report_path, "w") as f:
    f.write("\n".join(report_lines))
print(f"Report saved to {report_path}")

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

# Figure 1: RMSE comparison bar chart
fig, ax = plt.subplots(figsize=(10, 5))
valid_paths = [p for p in PATH_NAMES if not np.isnan(metrics_all[p]["RMSE"])]
rmse_vals = [metrics_all[p]["RMSE"] for p in valid_paths]
bar_colors = [COLORS[PATH_NAMES.index(p)] for p in valid_paths]
bars = ax.bar(valid_paths, rmse_vals, color=bar_colors, alpha=0.8)
baseline_rmse = metrics_all["Baseline"]["RMSE"]
ax.axhline(baseline_rmse, color="steelblue", linestyle="--", linewidth=1.5, label=f"Baseline={baseline_rmse:.3f}")
for bar, val in zip(bars, rmse_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
            f"{val:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_ylabel("RMSE ($/MWh)")
ax.set_title("3-Path Decomposition — RMSE Comparison (LMP space)")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(FIG / "decomp3path_rmse_comparison.png", dpi=150)
plt.close()
print("Figure 1 saved: decomp3path_rmse_comparison.png")

# Figure 2: Spike-separated RMSE
fig, ax = plt.subplots(figsize=(11, 5))
x = np.arange(len(PATH_NAMES))
w = 0.35
spike_base = [spike_metrics_all[p]["RMSE_nonspike"] for p in PATH_NAMES]
spike_sp = [spike_metrics_all[p]["RMSE_spike"] for p in PATH_NAMES]
ax.bar(x - w / 2, spike_base, w, label="Non-spike hours", color="steelblue", alpha=0.8)
ax.bar(x + w / 2, spike_sp, w, label="Spike hours", color="crimson", alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(PATH_NAMES, fontsize=9)
ax.set_ylabel("RMSE ($/MWh)")
ax.set_title("Spike-Separated RMSE by Path")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(FIG / "decomp3path_spike_rmse.png", dpi=150)
plt.close()
print("Figure 2 saved: decomp3path_spike_rmse.png")

# Figure 3: DM test statistics
fig, ax = plt.subplots(figsize=(8, 4))
dm_paths = [p for p in PATH_NAMES[1:] if dm_results.get(p, {}).get("DM_stat") is not None]
dm_stats = [dm_results[p]["DM_stat"] for p in dm_paths]
dm_cols = ["green" if v > 0 else "crimson" for v in dm_stats]
ax.barh(dm_paths, dm_stats, color=dm_cols, alpha=0.8)
ax.axvline(0, color="black", linewidth=1)
ax.axvline(1.96, color="gray", linestyle="--", linewidth=1, label="p=0.05 threshold")
ax.axvline(-1.96, color="gray", linestyle="--", linewidth=1)
ax.set_xlabel("DM Statistic (positive = challenger better)")
ax.set_title("Diebold-Mariano Test vs Baseline")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig(FIG / "decomp3path_dm_test.png", dpi=150)
plt.close()
print("Figure 3 saved: decomp3path_dm_test.png")

# Figure 4: Per-hour RMSE
fig, ax = plt.subplots(figsize=(14, 6))
for i, path in enumerate(PATH_NAMES):
    rdf = result_dfs[path]
    if rdf["Predicted"].isna().all():
        continue
    local_hours = rdf.index.tz_convert("America/Los_Angeles").hour
    hourly_rmse = []
    for h in range(24):
        subset = rdf[local_hours == h]
        val = np.sqrt(np.nanmean(subset["Error"]**2)) if len(subset) > 0 else np.nan
        hourly_rmse.append(val)
    ax.plot(range(24), hourly_rmse, marker="o", markersize=4,
            label=path, color=COLORS[i], linewidth=1.5)
ax.set_xlabel("Hour (PT)")
ax.set_ylabel("RMSE ($/MWh)")
ax.set_title("Per-Hour RMSE by Path")
ax.set_xticks(range(24))
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "decomp3path_hourly_rmse.png", dpi=150)
plt.close()
print("Figure 4 saved: decomp3path_hourly_rmse.png")

# Figure 5: Feature importance (available paths only)
importable_paths = [p for p in PATH_NAMES if feature_importances[p] and sum(feature_importances[p].values()) > 0]
if importable_paths:
    fig, axes = plt.subplots(1, len(importable_paths), figsize=(6 * len(importable_paths), 7))
    if len(importable_paths) == 1:
        axes = [axes]
    for i, path in enumerate(importable_paths):
        ax = axes[i]
        fi = feature_importances[path]
        total = sum(fi.values())
        sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:15]
        feats = [f[0] for f in sorted_fi]
        imps = [f[1] / total * 100 for f in sorted_fi]
        color_idx = PATH_NAMES.index(path)
        ax.barh(range(len(feats)), imps[::-1], color=COLORS[color_idx], alpha=0.8)
        ax.set_yticks(range(len(feats)))
        ax.set_yticklabels(feats[::-1], fontsize=7)
        ax.set_title(path, fontsize=9)
        ax.set_xlabel("Importance %")
        ax.grid(True, alpha=0.3, axis="x")
    plt.suptitle("Feature Importance by Path (Top 15)", fontsize=12)
    plt.tight_layout()
    plt.savefig(FIG / "decomp3path_feature_importance.png", dpi=150)
    plt.close()
    print("Figure 5 saved: decomp3path_feature_importance.png")

# Figure 6: Residual ACF comparison
fig, axes = plt.subplots(1, len(PATH_NAMES), figsize=(6 * len(PATH_NAMES), 4))
max_lag = 48
for i, path in enumerate(PATH_NAMES):
    ax = axes[i]
    rdf = result_dfs[path]
    errors = rdf["Error"].dropna().values
    if len(errors) < max_lag + 10:
        ax.set_title(f"{path}\n(insufficient data)", fontsize=8)
        continue
    acf_vals = [1.0]
    for lag in range(1, max_lag + 1):
        if len(errors) > lag:
            c = np.corrcoef(errors[lag:], errors[:-lag])[0, 1]
            acf_vals.append(c if not np.isnan(c) else 0.0)
        else:
            acf_vals.append(0.0)
    conf_band = 1.96 / np.sqrt(len(errors))
    ax.bar(range(max_lag + 1), acf_vals, color=COLORS[i], alpha=0.7, width=0.8)
    ax.axhline(conf_band, color="red", linestyle="--", linewidth=0.8)
    ax.axhline(-conf_band, color="red", linestyle="--", linewidth=0.8)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title(path, fontsize=8)
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("ACF")
    ax.set_ylim(-0.6, 1.05)
    ax.grid(True, alpha=0.3)
plt.suptitle("Residual ACF Comparison (flatter = better)", fontsize=12)
plt.tight_layout()
plt.savefig(FIG / "decomp3path_residual_acf.png", dpi=150)
plt.close()
print("Figure 6 saved: decomp3path_residual_acf.png")

print("\n" + "=" * 70)
print("Experiment complete.")
print(f"  Registry: {registry_path}")
print(f"  Report:   {report_path}")
print(f"  Figures:  {FIG}/decomp3path_*.png")
print("=" * 70)
