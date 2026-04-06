# Decomposition-Feature Consistency Rule

When subtracting a component from the prediction target, remove the corresponding features from the ML input.

## The problem

If you subtract the seasonal component from LMP (so the target becomes the residual), but keep `hour_sin`, `hour_cos`, `month_sin`, etc. as features, the model can learn to "undo" the subtraction. This wastes model capacity and suppresses the benefit of decomposition.

## How to apply

| What you subtracted from target | Features to REMOVE from X |
|--------------------------------|--------------------------|
| Seasonal (hourly + weekly + monthly) | hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos, is_weekend, is_peak |
| Fundamental (Net_Load, Solar response) | Load_lag1, Load_lag24, Load_roll24_mean, Solar_lag1, Net_Load_lag1 |
| Lag persistence (if residualized lags) | Replace LMP_lag* with residual_lag* |

## Why this matters

In a controlled experiment (Arm 1 vs Arm 2 vs Arm 3), keeping identical features across all arms:
- Makes the comparison look "fair" but actually biases AGAINST the decomposition approach
- The model has the information to reconstruct what was subtracted, negating the benefit
- True benefit of decomposition is only visible when redundant features are removed

## Origin

Discovered during experiment design review (2026-04-07). Original design kept 32 identical features across all arms.
