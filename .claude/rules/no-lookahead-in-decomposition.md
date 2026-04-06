# No Look-Ahead in Price Decomposition

Any statistic computed from price data that is subtracted from the prediction target MUST use only data available up to the prediction time.

## What this means

When decomposing LMP into components (seasonal profile, fundamental response, etc.) and subtracting them to create a residual target for ML:

1. **Seasonal profile** (hourly median, monthly baseline): Must be computed from training data ONLY within each walk-forward window. NEVER use full-dataset statistics.
2. **Regression coefficients** (Net_Load→LMP β): Must be fit on training data ONLY. Re-fit at each walk-forward step.
3. **Residualized lag features** (residual_lag1, etc.): The same train-only profile/β must be used to residualize the lag values.

## Why

If you compute `median(LMP at hour 19)` over the full dataset including OOS months, and then subtract it from OOS predictions, Arm 2/3 will have an unfair advantage over Arm 1. Any RMSE improvement could be entirely due to information leakage.

## Safe alternatives

- **Fourier harmonics** (sin/cos at 24h/12h/8h): Pure formulas with no data-fitted parameters — structurally immune to look-ahead. But amplitudes still need IS-only fitting.
- **Expanding-window statistics**: Re-compute at each walk-forward cutoff using only `t < t_cutoff` data.

## Origin

Discovered during experiment design review (2026-04-07). The original plan used full-dataset medians for the seasonal baseline.
