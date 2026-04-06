# Augment Experiment Results

> Date: 2026-04-07 | OOS: 2025-10-01 ~ 2026-04-05 | 27 WF windows | 648 hours

## Question
Does augmenting raw features with genuinely new derived features
(nonlinear transforms, thresholds, regime indicators) improve over baseline?

## Results

| Arm | RMSE | MAE | MAPE% | Dir% |
|-----|------|-----|-------|------|
| Arm 1 (Baseline, 32 feat) | 1.057 | 0.654 | 16.6 | 87.8 |
| Arm 8 (Augmented, 32+16) | 1.151 | 0.710 | 13.4 | 87.9 |

**RMSE change: +0.0937 (+8.86%)**
**DM test: stat=-2.627, p=0.0088 *****

## New Derived Features Added (16 total)

| Category | Features | Information NOT in raw features |
|----------|----------|-------------------------------|
| Anomaly signal | deviation_lag1, deviation_lag24 | How unusual is recent price vs seasonal norm |
| Supply curve | supply_curve_position, peaker/scarcity/oversupply_zone | Nonlinear merit order position + binary thresholds |
| Volatility regime | vol_ratio, high/low_vol_regime | Discrete regime states |
| Market regime | regime_solar_peak/evening_ramp/night/morning | Domain-driven market state |
| Spike risk | spike_risk | Composite risk signal |
| Momentum | momentum_zscore | Vol-normalized price change |
| Structural | post_break | Pre/post 2024-09-06 regime |

## Feature Importance Split (Arm 8)

- Original features: 88.1% of total importance
- New derived features: 11.9% of total importance

## Interpretation

Mixed result — the RMSE change is small and may not be practically significant.
