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

## Integrity Verification

All critical checks passed (verified post-run):

| Check | Result |
|-------|--------|
| C1: Seasonal profile no look-ahead | PASS — coefficients differ per WF window (intercept drifts ~0.07 per 7-day step) |
| C2: Arm1 and Arm3 identical features | PASS — same 32 features, same test timestamps, same actuals |
| C3: Arms 3/4/5 predictions in LMP space | PASS — pred_mean ≈ actual_mean ≈ 32 $/MWh (not near 0) |
| C4: OOS entirely post-structural-break | PASS — OOS starts 2025-10-01, break was 2024-09-06 |
| C5: No temporal leakage | PASS — max train timestamp < WF_START |

## Root Cause Analysis: Why Arms 3/4/5 Are Worse Than Arm 1

**Finding: The Fourier + OLS decomposition explains only ~38% of LMP variance (RMSE 20.7 vs LMP std 26.2).**

The residual target still has nearly the same variance as raw LMP. When Arm 3 trains LightGBM on this residual using the same base features (designed for raw LMP prediction), it cannot predict the residual as well as Arm 1 predicts raw LMP — because:

1. The features contain LMP lags (LMP_lag1, LMP_lag24) which are strong predictors of raw LMP but are *noisier* predictors of the residual (which has the seasonal + fundamental component stripped).
2. The seasonal component is a Fourier fit with RMSE=20.7 on train — this is not a tight baseline, so subtracting it introduces noise into the target rather than clarifying it.
3. Arm 4 partially recovers by replacing LMP_lags with residual_lags, but the fundamental OLS itself adds model error.

**Interpretation:** This is a valid experimental finding — the decompose-first approach only helps if the deterministic components are estimated with low error (e.g., RMSE << raw LMP std). With Fourier harmonics capturing ~38% of variance, the decomposition does not benefit a walk-forward LightGBM predictor.

The interaction effect (Arm4 - Arm2 - Arm3 + Arm1 = -1.808) shows that combining both changes partially rescues accuracy — the residual_lag features in Arm 4 partially compensate for the noisier target.

**Arm 1 dominance is a genuine result, not a bug.**

## Figures

- `exp_arm_comparison.png`: RMSE bar chart + spike-separated RMSE
- `exp_feature_importance.png`: Top-15 feature importance per arm
- `exp_residual_acf.png`: Residual ACF (whiter = better)
- `exp_regime_rmse.png`: Per-hour RMSE comparison
- `exp_contribution.png`: Decomposition contribution waterfall