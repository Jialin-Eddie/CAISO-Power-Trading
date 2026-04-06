"""Shared evaluation framework for model comparison.

IC = Spearman Rank Correlation between predicted and actual values.
Walk-forward: retrain every 7 days, predict next 24h.
Strict no-lookahead-bias: only lag features, time-based splits.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_squared_error, mean_absolute_error


LEAKY_COLS = ["Load", "Solar", "Wind", "NatGas", "Batteries", "Net_Load", "hour_x_solar"]


def get_fair_features(df):
    """Return feature columns with no data leakage."""
    exclude = ["LMP", "is_spike"] + LEAKY_COLS
    return [c for c in df.columns if c not in exclude]


def walk_forward_splits(df, start="2025-10-01", retrain_days=7, horizon_hours=24):
    """Generate walk-forward train/test splits. Yields (train_df, test_df) tuples."""
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = df.index.max()
    current = start_ts
    while current < end_ts:
        forecast_end = min(current + pd.Timedelta(hours=horizon_hours), end_ts)
        train = df[df.index < current]
        test = df[(df.index >= current) & (df.index < forecast_end)]
        if len(test) > 0 and len(train) > 168:
            yield train, test
        current += pd.Timedelta(days=retrain_days)


def compute_ic(y_true, y_pred):
    """Compute Information Coefficient (Spearman rank correlation)."""
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    if mask.sum() < 5:
        return np.nan
    return spearmanr(y_true[mask], y_pred[mask])[0]


def compute_daily_ic(results_df):
    """Compute IC per day, return series of daily ICs."""
    results_df = results_df.copy()
    results_df["date"] = results_df.index.date
    daily_ics = []
    for dt, grp in results_df.groupby("date"):
        if len(grp) >= 6:
            ic = compute_ic(grp["Actual"].values, grp["Predicted"].values)
            daily_ics.append({"date": dt, "IC": ic})
    return pd.DataFrame(daily_ics).set_index("date")


def compute_metrics(y_true, y_pred):
    """Compute full metric suite."""
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt, yp = y_true[mask], y_pred[mask]
    rmse = np.sqrt(mean_squared_error(yt, yp))
    mae = mean_absolute_error(yt, yp)
    ic = spearmanr(yt, yp)[0]
    pearson_r = pearsonr(yt, yp)[0]
    non_zero = yt != 0
    mape = np.mean(np.abs((yt[non_zero] - yp[non_zero]) / yt[non_zero])) * 100
    diff_t = np.diff(yt)
    diff_p = np.diff(yp)
    direction = np.mean(np.sign(diff_t) == np.sign(diff_p)) * 100 if len(diff_t) > 0 else 0
    return {
        "RMSE": rmse, "MAE": mae, "MAPE": mape,
        "IC": ic, "Pearson_R": pearson_r, "Direction%": direction,
    }
