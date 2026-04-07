# Diff Features Must Be Shifted

Any `diff()` feature used for prediction MUST include `.shift(1)` to avoid leaking the current-period target value.

## The Bug

```python
# WRONG — contains target value LMP(t):
feat["LMP_diff1"] = LMP.diff(1)      # = LMP(t) - LMP(t-1)
feat["LMP_diff24"] = LMP.diff(24)    # = LMP(t) - LMP(t-24)

# CORRECT — only uses past values:
feat["LMP_diff1"] = LMP.diff(1).shift(1)    # = LMP(t-1) - LMP(t-2)
feat["LMP_diff24"] = LMP.diff(24).shift(1)  # = LMP(t-1) - LMP(t-25)
```

## Why This Is Dangerous

`diff(k)` at time t = `value(t) - value(t-k)`. The `value(t)` term IS the prediction target. Ridge/Lasso can perfectly reconstruct the target: `target = diff + lag`, achieving R²=1.000. LightGBM partially exploits it (can't do exact addition), giving deceptively low RMSE.

## How to Detect

If Ridge/Lasso achieves R²>0.999 or RMSE near zero on any prediction task, check for unshifted diff features. This applies to ANY target variable (LMP, Load, Solar, etc.).

## Scope

This rule applies to ALL diff-type features: `diff(1)`, `diff(24)`, `diff(168)`, or any `value(t) - value(t-k)` computation. Always shift by at least 1 to ensure only past information is used.

## Origin

Discovered 2026-04-07. All 16 experiment arms used unshifted LMP_diff1/diff24 from features.parquet. Relative comparisons between arms remain valid (all equally affected), but absolute RMSE values are optimistic.
