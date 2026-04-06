# 5-Arm Factorial Experiment Results

> Generated: 2026-04-07 | WF period: 2025-10-01 to 2026-04-05

## Experiment Design

| Arm | Target | Features | Purpose |
|-----|--------|----------|---------|
| Arm 1 | LMP | Base 32 features | Baseline end-to-end |
| Arm 2 | LMP | Base + seasonal/fundamental predictions | Feature-add only |
| Arm 3 | LMP - Seasonal - Fundamental (residual) | Same base 32 as Arm 1 | Target-change only |
| Arm 4 | Residual (same as Arm 3) | Base + residual_lag features + deterministic context | Full decomposition pipeline |
| Arm 5 | LMP - LightGBM_Stage1 prediction | Same as Arm 4 | Stage1 = shallow LGBM |

**Critical invariants:**
- Seasonal Fourier amplitudes fit on train-only per WF window (no look-ahead)
- Fundamental OLS beta fit on train-only per WF window (no look-ahead)
- Arm 1 and Arm 3 feature columns are identical (assert verified in code)
- All predictions converted to LMP space before metric computation

## Overall Results (LMP Space)

| Arm | RMSE | MAE | MAPE% | Direction% |
|-----|------|-----|-------|------------|
| Arm1_Baseline | 1.057 | 0.654 | 16.57 | 87.8 |
| Arm2_FeatAdd | 1.100 | 0.663 | 15.17 | 85.8 |
| Arm3_TargetOnly | 3.350 | 2.635 | 40.60 | 75.1 |
| Arm4_FullPipeline | 1.586 | 1.090 | 18.90 | 80.5 |
| Arm5_LGBMStage1 | 2.818 | 2.080 | 53.06 | 79.3 |

## Spike-Separated RMSE

| Arm | RMSE (non-spike) | RMSE (spike) | N (spike) |
|-----|-----------------|-------------|-----------|
| Arm1_Baseline | 1.057 | nan | 0 |
| Arm2_FeatAdd | 1.100 | nan | 0 |
| Arm3_TargetOnly | 3.350 | nan | 0 |
| Arm4_FullPipeline | 1.586 | nan | 0 |
| Arm5_LGBMStage1 | 2.818 | nan | 0 |

## Diebold-Mariano Tests (vs Arm 1)

H0: equal predictive accuracy. Negative DM stat = challenger is better.

| Arm | DM Statistic | p-value | Significance |
|-----|-------------|---------|-------------|
| Arm2_FeatAdd | -1.034 | 0.3016 | n.s. |
| Arm3_TargetOnly | -15.094 | 0.0000 | **p<0.05** |
| Arm4_FullPipeline | -5.277 | 0.0000 | **p<0.05** |
| Arm5_LGBMStage1 | -11.501 | 0.0000 | **p<0.05** |

## Factorial Attribution

| Effect | RMSE Delta ($/MWh) | Interpretation |
|--------|-------------------|----------------|
| Arm2 - Arm1 (feature-add) | +0.043 | Value of adding deterministic predictions as features |
| Arm3 - Arm1 (target-change) | +2.293 | Value of residual target vs raw LMP |
| Arm4 - Arm1 (full pipeline) | +0.528 | Combined effect of decomposition |
| Arm4 - Arm2 - Arm3 + Arm1 (interaction) | -1.808 | Synergy/cancellation between target and feature changes |
| Arm5 - Arm4 (Stage1 complexity) | +1.232 | Effect of using LightGBM vs Fourier/OLS as Stage 1 |

## Figures

- `exp_arm_comparison.png`: RMSE bar chart + spike-separated RMSE
- `exp_feature_importance.png`: Top-15 feature importance per arm
- `exp_residual_acf.png`: Residual ACF (whiter = better)
- `exp_regime_rmse.png`: Per-hour RMSE comparison
- `exp_contribution.png`: Decomposition contribution waterfall