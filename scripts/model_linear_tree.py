"""Train Ridge and LightGBM models for CAISO SP15 LMP forecasting.

Walk-forward validation: retrain every 7 days, predict 24h ahead.
No lookahead bias: uses only lag/calendar features from get_fair_features().
"""
import sys
sys.path.insert(0, "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy")

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

from src.evaluation.evaluate import (
    get_fair_features,
    walk_forward_splits,
    compute_metrics,
    compute_daily_ic,
)

DATA_DIR = "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy/data/processed"

df = pd.read_parquet(f"{DATA_DIR}/features.parquet")
feature_cols = get_fair_features(df)
target = "LMP"

print(f"Dataset: {df.shape[0]} rows, {len(feature_cols)} fair features")
print(f"Date range: {df.index.min()} to {df.index.max()}")
print(f"Features: {feature_cols}\n")

lgb_params = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": 8,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "verbose": -1,
    "n_jobs": -1,
}


def train_ridge(X_train, y_train, X_test):
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)
    model = Ridge(alpha=1.0)
    model.fit(X_tr, y_train)
    return model.predict(X_te)


def train_lgbm(X_train, y_train, X_test):
    n_val = max(1, int(len(X_train) * 0.10))
    X_tr, X_val = X_train.iloc[:-n_val], X_train.iloc[-n_val:]
    y_tr, y_val = y_train.iloc[:-n_val], y_train.iloc[-n_val:]

    dtrain = lgb.Dataset(X_tr, label=y_tr)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)

    callbacks = [lgb.early_stopping(stopping_rounds=20, verbose=False), lgb.log_evaluation(period=-1)]
    model = lgb.train(
        lgb_params,
        dtrain,
        num_boost_round=500,
        valid_sets=[dval],
        callbacks=callbacks,
    )
    return model.predict(X_test)


model_configs = [
    ("Ridge", train_ridge, 0),
    ("LightGBM", train_lgbm, -999),
]

all_results = {}

for model_name, train_fn, fill_val in model_configs:
    print(f"=== Training {model_name} ===")
    all_preds, all_actuals, all_times = [], [], []

    splits = list(walk_forward_splits(df))
    print(f"  Walk-forward splits: {len(splits)}")

    for i, (train_df, test_df) in enumerate(splits):
        X_train = train_df[feature_cols].fillna(fill_val)
        y_train = train_df[target]
        X_test = test_df[feature_cols].fillna(fill_val)
        y_test = test_df[target]

        preds = train_fn(X_train, y_train, X_test)

        all_preds.extend(preds)
        all_actuals.extend(y_test.values)
        all_times.extend(test_df.index)

        if (i + 1) % 10 == 0:
            print(f"  Split {i+1}/{len(splits)} done")

    results = pd.DataFrame(
        {"Actual": all_actuals, "Predicted": all_preds},
        index=pd.DatetimeIndex(all_times),
    )
    results.index.name = "timestamp"

    out_path = f"{DATA_DIR}/preds_{model_name.lower()}.parquet"
    results.to_parquet(out_path)
    print(f"  Saved predictions to {out_path}")

    metrics = compute_metrics(np.array(all_actuals), np.array(all_preds))
    daily_ic_df = compute_daily_ic(results)
    ic_mean = daily_ic_df["IC"].mean()
    ic_std = daily_ic_df["IC"].std()
    ic_pos_pct = (daily_ic_df["IC"] > 0).mean() * 100

    print(f"\n  {model_name} Metrics:")
    print(f"    RMSE       = {metrics['RMSE']:.4f}")
    print(f"    MAE        = {metrics['MAE']:.4f}")
    print(f"    MAPE       = {metrics['MAPE']:.2f}%")
    print(f"    IC (Spear) = {metrics['IC']:.4f}")
    print(f"    Pearson_R  = {metrics['Pearson_R']:.4f}")
    print(f"    Direction% = {metrics['Direction%']:.1f}%")
    print(f"    Daily IC mean = {ic_mean:.4f}  std = {ic_std:.4f}  IC>0: {ic_pos_pct:.1f}%")
    print(f"    OOS rows   = {len(results)}")
    print()

    all_results[model_name] = {"metrics": metrics, "ic_mean": ic_mean, "ic_std": ic_std, "ic_pos_pct": ic_pos_pct}


print("\n========== FINAL SUMMARY ==========")
print(f"{'Model':<12} {'RMSE':>8} {'MAE':>8} {'IC':>8} {'Daily_IC':>10} {'Dir%':>8}")
print("-" * 60)
for name, res in all_results.items():
    m = res["metrics"]
    print(f"{name:<12} {m['RMSE']:>8.4f} {m['MAE']:>8.4f} {m['IC']:>8.4f} {res['ic_mean']:>10.4f} {m['Direction%']:>7.1f}%")
print("====================================")
