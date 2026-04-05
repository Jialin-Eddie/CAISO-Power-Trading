"""
train_lgbm_ridge.py
Train LightGBM and Ridge regression models for CAISO SP15 LMP price forecasting.
Time-based train/val/test split. No random splits to avoid lookahead bias.
"""

import gc
import os
import warnings

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy"
FIGURES_DIR = os.path.join(PROJECT_ROOT, "output", "figures")
REPORT_PATH = os.path.join(PROJECT_ROOT, "output", "model_lgbm_ridge.md")
os.makedirs(FIGURES_DIR, exist_ok=True)

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("Loading features.parquet ...")
df = pd.read_parquet(os.path.join(PROJECT_ROOT, "data", "processed", "features.parquet"))
print(f"  Shape: {df.shape}  |  Index range: {df.index.min()} → {df.index.max()}")

target = "LMP"
exclude_cols = ["LMP", "is_spike"]
feature_cols = [c for c in df.columns if c not in exclude_cols]

# Time-based split — strictly ordered, NO data leakage
train = df[df.index < "2025-10-01"]
val   = df[(df.index >= "2025-10-01") & (df.index < "2026-01-01")]
test  = df[df.index >= "2026-01-01"]

print(f"  Train: {len(train)} rows  |  Val: {len(val)} rows  |  Test: {len(test)} rows")

X_train, y_train = train[feature_cols].fillna(-999), train[target]
X_val,   y_val   = val[feature_cols].fillna(-999),   val[target]
X_test,  y_test  = test[feature_cols].fillna(-999),  test[target]

# ── 2. LightGBM ───────────────────────────────────────────────────────────────
print("\nTraining LightGBM ...")
dtrain = lgb.Dataset(X_train, y_train)
dval   = lgb.Dataset(X_val,   y_val, reference=dtrain)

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

lgbm_model = lgb.train(
    params, dtrain,
    num_boost_round=2000,
    valid_sets=[dval],
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)],
)
print(f"  Best iteration: {lgbm_model.best_iteration}")

lgbm_pred_test = lgbm_model.predict(X_test)
lgbm_pred_val  = lgbm_model.predict(X_val)

# ── 3. Ridge regression ───────────────────────────────────────────────────────
print("\nTraining Ridge regression ...")
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train.fillna(0))
X_val_s   = scaler.transform(X_val.fillna(0))
X_test_s  = scaler.transform(X_test.fillna(0))

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_s, y_train)
ridge_pred_test = ridge.predict(X_test_s)

# ── 4. Naive baselines ────────────────────────────────────────────────────────
# Pull lag values directly from the test set feature columns
naive_lag1_pred  = X_test["LMP_lag1"].values
naive_lag24_pred = X_test["LMP_lag24"].values

# ── 5. Evaluation ─────────────────────────────────────────────────────────────
def evaluate(y_true, y_pred, name):
    y_true = pd.Series(y_true).reset_index(drop=True)
    y_pred = pd.Series(y_pred).reset_index(drop=True)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    with np.errstate(divide="ignore", invalid="ignore"):
        mape = np.mean(np.abs((y_true - y_pred) / y_true.replace(0, np.nan))) * 100
    direction = np.mean(
        np.sign(y_true.diff().fillna(0)) == np.sign(y_pred.diff().fillna(0))
    ) * 100
    return {"Model": name, "RMSE": round(rmse, 4), "MAE": round(mae, 4),
            "MAPE%": round(mape, 2), "Direction%": round(direction, 2)}

results = [
    evaluate(y_test, naive_lag1_pred,  "Naive lag-1"),
    evaluate(y_test, naive_lag24_pred, "Naive lag-24"),
    evaluate(y_test, ridge_pred_test,  "Ridge"),
    evaluate(y_test, lgbm_pred_test,   "LightGBM"),
]
results_df = pd.DataFrame(results)

print("\n===== MODEL COMPARISON (TEST SET) =====")
print(results_df.to_string(index=False))

# ── 6. Peak vs Off-peak performance ──────────────────────────────────────────
# Peak: weekday HE07-22 (hour 6-21 in 0-indexed), off-peak: everything else
hour_local = test.index.tz_convert("America/Los_Angeles").hour
dow_local  = test.index.tz_convert("America/Los_Angeles").dayofweek  # 0=Mon

is_peak_mask = (dow_local < 5) & (hour_local >= 6) & (hour_local <= 21)

def rmse_subset(y_true, y_pred, mask):
    yt = np.array(y_true)[mask]
    yp = np.array(y_pred)[mask]
    return round(np.sqrt(mean_squared_error(yt, yp)), 4)

peak_offpeak = {
    "Model":           ["Naive lag-1", "Naive lag-24", "Ridge", "LightGBM"],
    "Peak RMSE":       [
        rmse_subset(y_test, naive_lag1_pred,  is_peak_mask),
        rmse_subset(y_test, naive_lag24_pred, is_peak_mask),
        rmse_subset(y_test, ridge_pred_test,  is_peak_mask),
        rmse_subset(y_test, lgbm_pred_test,   is_peak_mask),
    ],
    "Off-peak RMSE":   [
        rmse_subset(y_test, naive_lag1_pred,  ~is_peak_mask),
        rmse_subset(y_test, naive_lag24_pred, ~is_peak_mask),
        rmse_subset(y_test, ridge_pred_test,  ~is_peak_mask),
        rmse_subset(y_test, lgbm_pred_test,   ~is_peak_mask),
    ],
}
peak_df = pd.DataFrame(peak_offpeak)
print("\n===== PEAK vs OFF-PEAK RMSE =====")
print(peak_df.to_string(index=False))

# ── 7. Figure 1: Feature importance ──────────────────────────────────────────
print("\nPlotting feature importance ...")
importance = lgbm_model.feature_importance(importance_type="gain")
feat_imp = pd.Series(importance, index=feature_cols).sort_values(ascending=False).head(20)

fig, ax = plt.subplots(figsize=(14, 6))
feat_imp[::-1].plot.barh(ax=ax, color="steelblue")
ax.set_xlabel("Gain", fontsize=12)
ax.set_title("LightGBM Top 20 Feature Importance (Gain)", fontsize=14)
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "model_01_feature_importance.png"), dpi=150)
plt.close(fig)
print("  Saved model_01_feature_importance.png")

# Top 5 features
print("  Top 5 features by gain:")
for feat, val in feat_imp.head(5).items():
    print(f"    {feat}: {val:.1f}")

# ── 8. Figure 2: Prediction vs Actual (last 7 days of test) ──────────────────
print("\nPlotting predictions vs actual ...")
last7_mask = test.index >= (test.index[-1] - pd.Timedelta(days=7))
t7_idx     = test.index[last7_mask]
t7_actual  = y_test.values[last7_mask]
t7_lgbm    = lgbm_pred_test[last7_mask]
t7_ridge   = ridge_pred_test[last7_mask]
t7_naive1  = naive_lag1_pred[last7_mask]
t7_naive24 = naive_lag24_pred[last7_mask]

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(t7_idx, t7_actual,  label="Actual LMP",    color="black",    lw=1.8)
ax.plot(t7_idx, t7_lgbm,    label="LightGBM",      color="steelblue",lw=1.4, alpha=0.9)
ax.plot(t7_idx, t7_ridge,   label="Ridge",         color="darkorange",lw=1.2, alpha=0.85)
ax.plot(t7_idx, t7_naive1,  label="Naive lag-1",   color="green",    lw=1.0, linestyle="--", alpha=0.7)
ax.plot(t7_idx, t7_naive24, label="Naive lag-24",  color="red",      lw=1.0, linestyle=":",  alpha=0.7)
ax.set_xlabel("Time (UTC)", fontsize=11)
ax.set_ylabel("LMP ($/MWh)", fontsize=11)
ax.set_title("SP15 LMP: Actual vs Predicted — Last 7 Days of Test Set", fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "model_02_prediction_vs_actual.png"), dpi=150)
plt.close(fig)
print("  Saved model_02_prediction_vs_actual.png")

# ── 9. Figure 3: Residual analysis ───────────────────────────────────────────
print("\nPlotting residual analysis ...")
residuals = y_test.values - lgbm_pred_test
hour_arr  = test.index.tz_convert("America/Los_Angeles").hour

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Histogram
axes[0].hist(residuals, bins=60, color="steelblue", edgecolor="white", alpha=0.8)
axes[0].axvline(0, color="red", lw=1.5, linestyle="--")
axes[0].set_xlabel("Residual ($/MWh)", fontsize=11)
axes[0].set_ylabel("Count", fontsize=11)
axes[0].set_title("LightGBM Residual Distribution", fontsize=12)

# By hour-of-day
hourly_rmse = {}
for h in range(24):
    mask_h = hour_arr == h
    if mask_h.sum() > 0:
        hourly_rmse[h] = np.sqrt(np.mean(residuals[mask_h] ** 2))
hourly_s = pd.Series(hourly_rmse)
axes[1].bar(hourly_s.index, hourly_s.values, color="steelblue", alpha=0.8)
axes[1].set_xlabel("Hour of Day (Local PT)", fontsize=11)
axes[1].set_ylabel("RMSE ($/MWh)", fontsize=11)
axes[1].set_title("LightGBM RMSE by Hour of Day", fontsize=12)
axes[1].set_xticks(range(0, 24, 2))

plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "model_03_residual_analysis.png"), dpi=150)
plt.close(fig)
print("  Saved model_03_residual_analysis.png")

hardest_hours = hourly_s.sort_values(ascending=False).head(3)
print(f"  Hardest hours to predict (by RMSE): {hardest_hours.to_dict()}")

# ── 10. Clean up memory ───────────────────────────────────────────────────────
del dtrain, dval
gc.collect()

# ── 11. Summary print ─────────────────────────────────────────────────────────
lgbm_rmse    = results_df.loc[results_df["Model"] == "LightGBM",    "RMSE"].values[0]
naive1_rmse  = results_df.loc[results_df["Model"] == "Naive lag-1", "RMSE"].values[0]
beats_naive  = lgbm_rmse < naive1_rmse
beats_target = lgbm_rmse < 5.45

print(f"\n===== KEY RESULTS =====")
print(f"  LightGBM RMSE:     {lgbm_rmse}")
print(f"  Naive lag-1 RMSE:  {naive1_rmse}")
print(f"  Beats Naive lag-1: {beats_naive}")
print(f"  Beats target 5.45: {beats_target}")

# ── 12. Write report ──────────────────────────────────────────────────────────
print(f"\nWriting report to {REPORT_PATH} ...")

def md_table(df):
    header = "| " + " | ".join(df.columns) + " |"
    sep    = "| " + " | ".join(["---"] * len(df.columns)) + " |"
    rows   = "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in df.values)
    return "\n".join([header, sep, rows])

report = f"""# CAISO SP15 LMP 价格预测模型报告

**生成日期:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}
**数据范围:** {df.index.min().date()} → {df.index.max().date()}
**训练集:** {train.index.min().date()} → {train.index.max().date()} ({len(train)} 小时)
**验证集:** {val.index.min().date()} → {val.index.max().date()} ({len(val)} 小时)
**测试集:** {test.index.min().date()} → {test.index.max().date()} ({len(test)} 小时)

---

## 1. 模型性能对比（测试集）

{md_table(results_df)}

**结论:** LightGBM 测试集 RMSE = **{lgbm_rmse}**，
{'**优于** Naive lag-1 基准 (RMSE = ' + str(naive1_rmse) + ')' if beats_naive else '**未优于** Naive lag-1 基准 (RMSE = ' + str(naive1_rmse) + ')'}，
{'**达到**' if beats_target else '**未达到**'} 目标阈值 RMSE < 5.45。

---

## 2. 峰时 vs 非峰时 RMSE 分析

峰时定义：工作日（周一至周五）HE07–22（本地太平洋时间 06:00–21:59）

{md_table(peak_df)}

**分析:** 峰时电价波动更剧烈（受负荷高峰、太阳能爬坡影响），模型在峰时的预测难度更高。

---

## 3. LightGBM 特征重要性（Gain，前 10 名）

| 排名 | 特征 | Gain |
| --- | --- | --- |
""" + "\n".join(
    f"| {i+1} | {feat} | {gain:.1f} |"
    for i, (feat, gain) in enumerate(feat_imp.head(10).items())
) + f"""

**洞察:**
- 滞后价格特征（LMP_lag1、LMP_lag24 等）是最强预测信号，体现了电价的自相关性。
- 负荷与净负荷（Load、Net_Load）捕捉供需平衡，是重要的基本面驱动因素。
- 时间特征（hour、hour_sin/cos）反映日内周期性规律。
- 太阳能相关特征（Solar、hour_x_solar）在净负荷定价中有重要作用，与加州鸭形曲线一致。

---

## 4. 逐小时预测难度（LightGBM 残差分析）

最难预测的 3 个小时（本地时间，RMSE 最高）：
{chr(10).join(f'- 第 {h:02d} 时: RMSE = {v:.4f}' for h, v in hardest_hours.items())}

这些时段通常对应太阳能出力快速变化（清晨/傍晚爬坡）或负荷尖峰，价格波动较大。

---

## 5. 模型方法说明

- **LightGBM:** 梯度提升树，`num_leaves=63`，`max_depth=8`，早停（验证集 RMSE，patience=50）
- **Ridge 回归:** 标准化后的线性模型（`alpha=1.0`），捕捉线性关系作为对照
- **Naive lag-1 / lag-24:** 直接用前 1 小时 / 前 24 小时价格作为预测，提供无模型基准

## 6. 图表文件

| 文件 | 说明 |
| --- | --- |
| `output/figures/model_01_feature_importance.png` | LightGBM 前 20 特征重要性（Gain） |
| `output/figures/model_02_prediction_vs_actual.png` | 测试集最后 7 天实际 vs 预测对比 |
| `output/figures/model_03_residual_analysis.png` | 残差分布 + 逐小时 RMSE |
"""

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write(report)

print(f"  Report saved.")
print("\nDone.")
