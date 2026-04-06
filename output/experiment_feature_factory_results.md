# Feature Factory Experiment Results

> Date: 2026-04-07 | OOS: 2025-10-01 ~ 2026-04-05 | 27 WF windows | 648 hours

## Core Question

Does replacing raw features with domain-informed derived features (Feature Factory)
improve LMP prediction, compared to end-to-end LightGBM with raw features?

## Results

| Arm | RMSE | MAE | MAPE% | Dir% | vs Arm1 |
|-----|------|-----|-------|------|---------|
| Arm 1 (Baseline) | **1.057** | 0.654 | 16.6 | 87.8 | — |
| Arm 6 (FF-Fourier) | 1.661 | 1.199 | 22.2 | 81.3 | DM=-7.723, p=0.0000 |
| Arm 7 (FF-Median) | 1.675 | 1.211 | 25.9 | 82.4 | DM=-7.372, p=0.0000 |

## Experiment Design

- **Arm 1**: raw 32 features → LightGBM → predict LMP (baseline)
- **Arm 6**: Feature Factory (Fourier seasonal + OLS fundamental) → ~25 derived features → LightGBM → predict LMP
- **Arm 7**: Feature Factory (hourly median seasonal + OLS fundamental) → ~25 derived features → LightGBM → predict LMP

**Key design principle**: Stage 2 sees ONLY derived features. No original features. No shortcuts.

## Feature Factory Design

Stage 1 generates 27 derived features in 8 categories:
1. Seasonal intelligence: seasonal_pred, deviation_lag1/24/168
2. Fundamental intelligence: fundamental_pred, supply_curve_position, peaker_zone
3. Residual dynamics: residual_diff1/24, deviation_roll24_mean
4. Volatility regime: ewma_vol, vol_ratio, vol_regime_high
5. Price regime: price_zscore
6. Spike risk: neg_price_24h_count, recent_max_deviation
7. LMP components: energy/congestion/loss lag1
8. Market regime: solar_peak, evening_ramp, night, morning indicators

## Interpretation

Arm 1 still wins — raw features contain information that the Feature Factory does not fully capture.

## Figures
- `exp_ff_rmse_comparison.png` — RMSE bar chart
- `exp_ff_feature_importance.png` — Feature importance: raw vs derived
- `exp_ff_regime_rmse.png` — RMSE by market regime
