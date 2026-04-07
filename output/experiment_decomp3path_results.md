# Experiment: 3-Path Decomposition Results

**Run date**: 2026-04-07
**WF period**: 2025-10-01 to 2026-04-05
**Iterations**: 27
**GPU available**: True
**TFT enabled**: False

## Metrics (LMP space)

| Path | RMSE | MAE | MAPE% | Direction% | IC |
|------|------|-----|-------|-----------|-----|
| Baseline | 1.057 | 0.654 | 16.57 | 87.8% | 0.9987 |
| Path1_VMD | 45.959 | 43.288 | 632.15 | 57.5% | 0.5554 |
| Path2_TFT | N/A | N/A | N/A | N/A | N/A |
| Path3_ErrStack | 1.004 | 0.625 | 15.25 | 87.9% | 0.9987 |

## Diebold-Mariano Tests (vs Baseline)

| Path | DM-stat | p-value | Conclusion |
|------|---------|---------|------------|
| Path1_VMD | -39.207 | 0.0000 | challenger WORSE (p<0.05) |
| Path2_TFT | N/A | N/A | insufficient data |
| Path3_ErrStack | 5.011 | 0.0000 | challenger better (p<0.05) |

## Design Notes

- **Path 1 (VMD)**: VMD run on train-only data. Reconstruction assert < 1e-6. Per-IMF features use only imf lags (no raw LMP lags). joblib Parallel n_jobs=4.
- **Path 2 (TFT)**: GPU required. Skipped if GPU unavailable ！ no CPU fallback by design.
- **Path 3 (ErrStack)**: Stage2 includes stage1_pred as anchor feature. Error lags from temporal last-20% of training data (pseudo-OOS).

## Figures

- `decomp3path_rmse_comparison.png` ！ RMSE bar chart
- `decomp3path_spike_rmse.png` ！ spike-separated RMSE
- `decomp3path_dm_test.png` ！ DM test statistics
- `decomp3path_hourly_rmse.png` ！ per-hour RMSE
- `decomp3path_feature_importance.png` ！ top features
- `decomp3path_residual_acf.png` ！ residual ACF