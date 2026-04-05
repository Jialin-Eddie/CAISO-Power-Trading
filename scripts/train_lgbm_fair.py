"""Fair LightGBM: no data leakage — only lag/historical features allowed.

Removes all contemporaneous features (Load, Solar, Net_Load, NatGas, Batteries)
that would not be available at prediction time. Only uses lag versions.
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
from sklearn.metrics import mean_squared_error, mean_absolute_error

df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "features.parquet")

LEAKY_COLS = ["Load", "Solar", "Wind", "NatGas", "Batteries", "Net_Load", "hour_x_solar"]
FAIR_FEATURE_COLS = [c for c in df.columns if c not in ["LMP", "is_spike"] + LEAKY_COLS]

print("=" * 60)
print("Fair LightGBM (No Data Leakage)")
print("=" * 60)
print(f"\nRemoved leaky columns: {LEAKY_COLS}")
print(f"Remaining features ({len(FAIR_FEATURE_COLS)}):")
for i, c in enumerate(FAIR_FEATURE_COLS):
    print(f"  [{i:2d}] {c}")

train = df[df.index < "2025-10-01"]
val = df[(df.index >= "2025-10-01") & (df.index < "2026-01-01")]
test = df[df.index >= "2026-01-01"]

X_train = train[FAIR_FEATURE_COLS].fillna(-999)
y_train = train["LMP"]
X_val = val[FAIR_FEATURE_COLS].fillna(-999)
y_val = val["LMP"]
X_test = test[FAIR_FEATURE_COLS].fillna(-999)
y_test = test["LMP"]

print(f"\nTrain: {len(train)} | Val: {len(val)} | Test: {len(test)}")

dtrain = lgb.Dataset(X_train, y_train)
dval = lgb.Dataset(X_val, y_val, reference=dtrain)

params = {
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

print("\n--- Training LightGBM (fair) ---")
model = lgb.train(
    params, dtrain,
    num_boost_round=2000,
    valid_sets=[dval],
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(200)],
)

pred_test = model.predict(X_test)
pred_val = model.predict(X_val)

naive1 = test["LMP_lag1"].values
naive24 = test["LMP_lag24"].values

def calc_metrics(y_true, y_pred, name):
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt, yp = y_true[mask], y_pred[mask]
    rmse = np.sqrt(mean_squared_error(yt, yp))
    mae = mean_absolute_error(yt, yp)
    non_zero = yt != 0
    mape = np.mean(np.abs((yt[non_zero] - yp[non_zero]) / yt[non_zero])) * 100
    diff_true = np.diff(yt)
    diff_pred = np.diff(yp)
    direction = np.mean(np.sign(diff_true) == np.sign(diff_pred)) * 100
    print(f"  {name:25s} | RMSE={rmse:7.3f} | MAE={mae:7.3f} | MAPE={mape:6.1f}% | Dir={direction:5.1f}%")
    return {"Model": name, "RMSE": rmse, "MAE": mae, "MAPE": mape, "Direction": direction}

print("\n" + "=" * 80)
print("TEST SET RESULTS (Fair — No Leakage)")
print("=" * 80)
results = []
results.append(calc_metrics(y_test.values, naive1, "Naive lag-1"))
results.append(calc_metrics(y_test.values, naive24, "Naive lag-24"))
results.append(calc_metrics(y_test.values, pred_test, "LightGBM (fair)"))

leaky_pred_test = None
try:
    leaky_model = lgb.Booster(model_file=str(PROJECT_ROOT / "models" / "lgbm_leaky.txt"))
    leaky_pred_test = leaky_model.predict(test[[c for c in df.columns if c not in ["LMP", "is_spike"]]].fillna(-999))
except Exception:
    pass

print("\n" + "=" * 80)
print("COMPARISON: Fair vs Leaky vs Naive")
print("=" * 80)
print(f"  {'Model':25s} | {'RMSE':>7s} | {'vs Naive':>10s}")
print(f"  {'-'*25} | {'-'*7} | {'-'*10}")
for r in results:
    vs = f"{(r['RMSE'] / results[0]['RMSE'] - 1)*100:+.1f}%" if r['Model'] != "Naive lag-1" else "baseline"
    print(f"  {r['Model']:25s} | {r['RMSE']:7.3f} | {vs:>10s}")

print("\n--- Peak vs Off-Peak (Fair LightGBM) ---")
test_local = test.copy()
test_local["pred"] = pred_test
test_local["hour_local"] = test_local.index.tz_convert("America/Los_Angeles").hour
test_local["dow_local"] = test_local.index.tz_convert("America/Los_Angeles").dayofweek

peak_mask = (test_local["hour_local"] >= 7) & (test_local["hour_local"] <= 22) & (test_local["dow_local"] < 5)
peak = test_local[peak_mask]
offpeak = test_local[~peak_mask]

peak_rmse = np.sqrt(mean_squared_error(peak["LMP"], peak["pred"]))
offpeak_rmse = np.sqrt(mean_squared_error(offpeak["LMP"], offpeak["pred"]))
print(f"  Peak RMSE:     {peak_rmse:.3f} ({len(peak)} hours)")
print(f"  Off-Peak RMSE: {offpeak_rmse:.3f} ({len(offpeak)} hours)")

importance = model.feature_importance(importance_type="gain")
feat_imp = pd.DataFrame({"feature": FAIR_FEATURE_COLS, "gain": importance}).sort_values("gain", ascending=False)

print("\n--- Top 15 Features (Fair) ---")
for _, row in feat_imp.head(15).iterrows():
    print(f"  {row['feature']:25s} | gain={row['gain']:.0f}")

OUT = PROJECT_ROOT / "output"
FIG = OUT / "figures"

fig, ax = plt.subplots(figsize=(14, 6))
top20 = feat_imp.head(20)
ax.barh(range(len(top20)), top20["gain"].values, color="steelblue")
ax.set_yticks(range(len(top20)))
ax.set_yticklabels(top20["feature"].values)
ax.invert_yaxis()
ax.set_xlabel("Feature Importance (Gain)")
ax.set_title("LightGBM Fair Model — Top 20 Features (No Leakage)")
plt.tight_layout()
plt.savefig(FIG / "model_fair_01_feature_importance.png", dpi=150)
plt.close()

fig, axes = plt.subplots(2, 1, figsize=(14, 10))
last7 = test_local.tail(168)
ax = axes[0]
ax.plot(last7.index, last7["LMP"], "k-", label="Actual", linewidth=1.5)
ax.plot(last7.index, last7["pred"], "b--", label="LightGBM Fair", alpha=0.8)
ax.plot(last7.index, last7["LMP_lag1"], "r:", label="Naive lag-1", alpha=0.6)
ax.legend()
ax.set_ylabel("LMP ($/MWh)")
ax.set_title("Last 7 Days: Actual vs Fair LightGBM vs Naive")
ax.grid(True, alpha=0.3)

ax = axes[1]
residuals = last7["LMP"] - last7["pred"]
ax.bar(last7.index, residuals, width=0.04, color="steelblue", alpha=0.7)
ax.axhline(0, color="k", linewidth=0.5)
ax.set_ylabel("Residual ($/MWh)")
ax.set_title("Fair LightGBM Residuals")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "model_fair_02_prediction_vs_actual.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
all_resid = y_test.values - pred_test
ax = axes[0]
ax.hist(all_resid, bins=80, edgecolor="k", alpha=0.7, color="steelblue")
ax.axvline(0, color="r", linestyle="--")
ax.set_xlabel("Residual ($/MWh)")
ax.set_title(f"Fair LightGBM Residuals (mean={np.mean(all_resid):.2f}, std={np.std(all_resid):.2f})")

ax = axes[1]
test_local["resid"] = all_resid
hourly_rmse = test_local.groupby("hour_local")["resid"].apply(lambda x: np.sqrt(np.mean(x**2)))
ax.bar(hourly_rmse.index, hourly_rmse.values, color="coral", edgecolor="k")
ax.set_xlabel("Hour (PT)")
ax.set_ylabel("RMSE ($/MWh)")
ax.set_title("Fair LightGBM RMSE by Hour of Day")
plt.tight_layout()
plt.savefig(FIG / "model_fair_03_residual_by_hour.png", dpi=150)
plt.close()

report = f"""# LightGBM Fair Model (无数据泄漏) — 结果报告

## 背景

原始模型使用了同时刻的 Load、Solar、Net_Load 等特征，这些在真实预测场景中不可用。
Fair 版模型仅使用历史/滞后特征，反映真实可操作的预测能力。

## 去除的泄漏特征
{', '.join(LEAKY_COLS)}

## 保留的特征 ({len(FAIR_FEATURE_COLS)} 个)
主要包括：LMP 滞后值 (lag1/2/24/168)、滚动统计量、Energy/Congestion/Loss 分量滞后、
Load 滞后值 (lag1/24)、时间特征 (hour/dow/month)、周末/高峰标记等。

## 测试集结果

| 模型 | RMSE | MAE | MAPE% | 方向准确率% |
|------|------|-----|-------|------------|
| Naive lag-1 | {results[0]['RMSE']:.3f} | {results[0]['MAE']:.3f} | {results[0]['MAPE']:.1f} | {results[0]['Direction']:.1f} |
| Naive lag-24 | {results[1]['RMSE']:.3f} | {results[1]['MAE']:.3f} | {results[1]['MAPE']:.1f} | {results[1]['Direction']:.1f} |
| **LightGBM Fair** | **{results[2]['RMSE']:.3f}** | **{results[2]['MAE']:.3f}** | **{results[2]['MAPE']:.1f}** | **{results[2]['Direction']:.1f}** |

## 分时段表现
- Peak RMSE: {peak_rmse:.3f}
- Off-Peak RMSE: {offpeak_rmse:.3f}

## Top 10 特征
"""
for i, (_, row) in enumerate(feat_imp.head(10).iterrows()):
    report += f"{i+1}. **{row['feature']}** (gain={row['gain']:.0f})\n"

report += f"""
## 结论

1. Fair 模型 RMSE = {results[2]['RMSE']:.3f}，{'优于' if results[2]['RMSE'] < results[0]['RMSE'] else '劣于'} Naive lag-1 ({results[0]['RMSE']:.3f})
2. 去掉泄漏特征后，模型的真实预测能力{'仍然显著' if results[2]['RMSE'] < results[0]['RMSE'] else '有所下降，但'}
3. LMP_lag1 仍是最重要特征 — 电价有强 AR(1) 结构
4. Load_lag1 和时间特征提供了额外预测力
5. 面试关键论点：理解数据泄漏并主动消除，比盲目追求低 RMSE 更重要
"""

with open(OUT / "model_fair_results.md", "w", encoding="utf-8") as f:
    f.write(report)

print(f"\nReport saved to output/model_fair_results.md")
print(f"Figures saved to output/figures/model_fair_*.png")
print("\n[DONE]")
