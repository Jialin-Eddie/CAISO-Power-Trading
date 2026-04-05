"""Feature engineering pipeline for CAISO LMP price forecasting.

Builds a unified feature matrix from raw data (LMP, load, fuel mix).
All timestamps unified to UTC to avoid DST issues.

Output: data/processed/features.parquet
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
from src.config import DATA_RAW, DATA_PROCESSED

def load_parquet_dir(dirpath, tz_convert="UTC"):
    """Load all parquet files from a directory, concat, convert tz."""
    files = sorted(Path(dirpath).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files in {dirpath}")
    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    if "Time" in df.columns:
        df["Time"] = pd.to_datetime(df["Time"]).dt.tz_convert(tz_convert)
    return df

def build_lmp_features(lmp_raw):
    """Build LMP price features for SP15 hub."""
    sp15 = lmp_raw[lmp_raw["Location"] == "TH_SP15_GEN-APND"].copy()
    sp15 = sp15.sort_values("Time").drop_duplicates(subset=["Time"], keep="last")
    sp15 = sp15.set_index("Time")
    cols_keep = ["LMP", "Energy", "Congestion", "Loss"]
    sp15 = sp15[cols_keep]
    sp15 = sp15.asfreq("h")
    sp15 = sp15.interpolate(method="linear", limit=3)

    feat = pd.DataFrame(index=sp15.index)
    feat["LMP"] = sp15["LMP"]

    feat["LMP_lag1"] = sp15["LMP"].shift(1)
    feat["LMP_lag2"] = sp15["LMP"].shift(2)
    feat["LMP_lag24"] = sp15["LMP"].shift(24)
    feat["LMP_lag168"] = sp15["LMP"].shift(168)

    feat["LMP_diff1"] = sp15["LMP"].diff(1)
    feat["LMP_diff24"] = sp15["LMP"].diff(24)

    feat["LMP_roll24_mean"] = sp15["LMP"].rolling(24, min_periods=12).mean()
    feat["LMP_roll24_std"] = sp15["LMP"].rolling(24, min_periods=12).std()
    feat["LMP_roll168_mean"] = sp15["LMP"].rolling(168, min_periods=84).mean()

    feat["LMP_zscore"] = (sp15["LMP"] - feat["LMP_roll168_mean"]) / feat["LMP_roll24_std"].replace(0, np.nan)

    feat["Energy_lag1"] = sp15["Energy"].shift(1)
    feat["Congestion_lag1"] = sp15["Congestion"].shift(1)
    feat["Loss_lag1"] = sp15["Loss"].shift(1)

    return feat

def build_time_features(index):
    """Build temporal features from datetime index."""
    feat = pd.DataFrame(index=index)
    local = index.tz_convert("America/Los_Angeles")

    feat["hour"] = local.hour
    feat["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    feat["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    feat["dow"] = local.dayofweek
    feat["dow_sin"] = np.sin(2 * np.pi * local.dayofweek / 7)
    feat["dow_cos"] = np.cos(2 * np.pi * local.dayofweek / 7)
    feat["month"] = local.month
    feat["month_sin"] = np.sin(2 * np.pi * local.month / 12)
    feat["month_cos"] = np.cos(2 * np.pi * local.month / 12)
    feat["is_weekend"] = (local.dayofweek >= 5).astype(int)
    feat["is_peak"] = ((local.hour >= 7) & (local.hour <= 22) & (local.dayofweek < 5)).astype(int)

    return feat

def build_load_features(load_raw, target_index):
    """Build load features aligned to target index."""
    load_raw = load_raw.copy()
    load_raw["Time"] = pd.to_datetime(load_raw["Time"]).dt.tz_convert("UTC")

    load_cols = [c for c in load_raw.columns if "load" in c.lower() or "mw" in c.lower() or c == "Load"]
    if not load_cols:
        numeric = load_raw.select_dtypes(include=[np.number]).columns.tolist()
        load_cols = [c for c in numeric if c != "Time"]

    load_hourly = load_raw.set_index("Time").resample("h")[load_cols].mean()
    load_hourly = load_hourly.reindex(target_index)
    load_hourly = load_hourly.interpolate(method="linear", limit=3)

    feat = pd.DataFrame(index=target_index)
    load_col = load_cols[0] if load_cols else None
    if load_col:
        feat["Load"] = load_hourly[load_col]
        feat["Load_lag1"] = feat["Load"].shift(1)
        feat["Load_lag24"] = feat["Load"].shift(24)
        feat["Load_roll24_mean"] = feat["Load"].rolling(24, min_periods=12).mean()

    return feat

def build_solar_features(fuel_raw, target_index):
    """Build solar/wind/net-load features from fuel mix data.

    gridstatus fuel_mix format: columns ARE the fuel types (Solar, Wind, etc.)
    already in wide format, not long format.
    """
    fuel_raw = fuel_raw.copy()
    fuel_raw["Time"] = pd.to_datetime(fuel_raw["Time"]).dt.tz_convert("UTC")
    fuel_raw = fuel_raw.set_index("Time")
    drop_cols = [c for c in fuel_raw.columns if c in ("Interval Start", "Interval End")]
    fuel_raw = fuel_raw.drop(columns=drop_cols, errors="ignore")
    fuel_hourly = fuel_raw.resample("h").mean()
    fuel_hourly = fuel_hourly.reindex(target_index)
    fuel_hourly = fuel_hourly.interpolate(method="linear", limit=3)

    feat = pd.DataFrame(index=target_index)

    if "Solar" in fuel_hourly.columns:
        feat["Solar"] = fuel_hourly["Solar"]
        feat["Solar_lag1"] = feat["Solar"].shift(1)
    if "Wind" in fuel_hourly.columns:
        feat["Wind"] = fuel_hourly["Wind"]
    if "Natural Gas" in fuel_hourly.columns:
        feat["NatGas"] = fuel_hourly["Natural Gas"]
    if "Batteries" in fuel_hourly.columns:
        feat["Batteries"] = fuel_hourly["Batteries"]

    return feat

def build_spike_labels(lmp_series, threshold_sigma=3, neg_threshold=-20):
    """Label spike events for classification model."""
    mean_val = lmp_series.mean()
    std_val = lmp_series.std()
    threshold_up = mean_val + threshold_sigma * std_val
    is_spike = ((lmp_series > threshold_up) | (lmp_series < neg_threshold)).astype(int)
    print(f"  Spike threshold: >{threshold_up:.1f} or <{neg_threshold} $/MWh")
    print(f"  Spike count: {is_spike.sum()} / {len(is_spike)} ({100*is_spike.mean():.1f}%)")
    return is_spike

def main():
    print("=" * 60)
    print("Phase 1: Feature Engineering Pipeline")
    print("=" * 60)

    print("\n[1/5] Loading raw data...")
    lmp_raw = load_parquet_dir(DATA_RAW / "dam_lmp")
    print(f"  LMP: {len(lmp_raw)} rows, cols: {lmp_raw.columns.tolist()}")

    load_raw = load_parquet_dir(DATA_RAW / "load_actual")
    print(f"  Load: {len(load_raw)} rows, cols: {load_raw.columns.tolist()}")

    fuel_raw = load_parquet_dir(DATA_RAW / "fuel_mix")
    print(f"  Fuel: {len(fuel_raw)} rows, cols: {fuel_raw.columns.tolist()}")

    print("\n[2/5] Building LMP features...")
    lmp_feat = build_lmp_features(lmp_raw)
    print(f"  LMP features: {lmp_feat.shape}")

    print("\n[3/5] Building time features...")
    time_feat = build_time_features(lmp_feat.index)
    print(f"  Time features: {time_feat.shape}")

    print("\n[4/5] Building load & solar features...")
    load_feat = build_load_features(load_raw, lmp_feat.index)
    print(f"  Load features: {load_feat.shape}")

    solar_feat = build_solar_features(fuel_raw, lmp_feat.index)
    print(f"  Solar features: {solar_feat.shape}")

    print("\n[5/5] Merging all features...")
    features = pd.concat([lmp_feat, time_feat, load_feat, solar_feat], axis=1)

    if "Load" in features.columns and "Solar" in features.columns:
        features["Net_Load"] = features["Load"] - features.get("Solar", 0) - features.get("Wind", 0)
        features["Net_Load_lag1"] = features["Net_Load"].shift(1)

    if "hour" in features.columns and "is_weekend" in features.columns:
        features["hour_x_weekend"] = features["hour"] * features["is_weekend"]
    if "hour" in features.columns and "Solar" in features.columns:
        features["hour_x_solar"] = features["hour"] * features["Solar"].fillna(0)

    features["is_spike"] = build_spike_labels(features["LMP"])

    features["LMP_lag24_max"] = features["LMP"].rolling(24, min_periods=12).max().shift(1)
    features["neg_price_24h_count"] = (features["LMP"] < 0).rolling(24, min_periods=1).sum().shift(1)

    features = features.dropna(subset=["LMP_lag168"])
    print(f"\n  Final feature matrix: {features.shape}")
    print(f"  Date range: {features.index.min()} to {features.index.max()}")
    print(f"  NaN summary (top 5):")
    nan_counts = features.isnull().sum().sort_values(ascending=False).head(5)
    for col, cnt in nan_counts.items():
        print(f"    {col}: {cnt} ({100*cnt/len(features):.1f}%)")

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out_path = DATA_PROCESSED / "features.parquet"
    features.to_parquet(out_path)
    print(f"\n  Saved to {out_path} ({out_path.stat().st_size/1024:.0f} KB)")

    print("\n  Feature columns:")
    for i, c in enumerate(features.columns):
        print(f"    [{i:2d}] {c}")

    print("\n  Train/Val/Test split boundaries:")
    print(f"    Train:      ... to 2025-09-30")
    print(f"    Validation: 2025-10-01 to 2025-12-31")
    print(f"    Test:       2026-01-01 to ...")

    train = features[features.index < "2025-10-01"]
    val = features[(features.index >= "2025-10-01") & (features.index < "2026-01-01")]
    test = features[features.index >= "2026-01-01"]
    print(f"    Train: {len(train)} rows | Val: {len(val)} rows | Test: {len(test)} rows")

    print("\n[DONE] Feature engineering complete.")

if __name__ == "__main__":
    main()
