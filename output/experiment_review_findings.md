# Experiment Design Review: Decompose-First vs End-to-End LMP Forecasting

> Reviewed: 2026-04-07
> Reviewer: Independent QA agent (senior quant researcher perspective)
> Status: Pre-implementation review — issues must be resolved before coding

---

## Summary

We designed a 3-arm experiment comparing end-to-end LightGBM (Arm 1) vs decompose-then-predict (Arms 2/3) for CAISO SP15 DAM LMP forecasting. An independent reviewer found **2 critical, 3 high, and 3 medium severity issues**. All must be addressed before implementation.

---

## Critical Issues

### C1. Seasonal Profile Look-Ahead Bias

**Problem:** The Tier 1 seasonal baseline (hourly median, monthly median) was to be computed over the full dataset — including OOS data (2025-10 ~ 2026-04). This means October 2025 predictions would use October 2025 prices in the seasonal profile.

**Impact:** Arm 2/3 would have an unfair advantage over Arm 1, making the experiment comparison invalid. Any RMSE improvement could be entirely due to information leakage, not the decomposition methodology.

**Fix (two options):**

Option A — **Expanding-window seasonal profile**: For each walk-forward split, compute the hourly/monthly median using ONLY training data up to the current cutoff:
```python
for train, test in walk_forward_splits(df):
    hourly_profile = train.groupby(train.index.hour)["LMP"].median()
    # Apply train-derived profile to test
```

Option B — **Fourier harmonic basis** (preferred): Replace the fitted median profile with pure-formula sin/cos harmonics at 24h/12h/8h periods. These have ZERO fitted parameters (only the hour value is needed), so look-ahead bias is structurally impossible:
```python
seasonal_24 = A1 * sin(2*pi*hour/24) + B1 * cos(2*pi*hour/24)
seasonal_12 = A2 * sin(2*pi*hour/12) + B2 * cos(2*pi*hour/12)
seasonal_8  = A3 * sin(2*pi*hour/8)  + B3 * cos(2*pi*hour/8)
```
Note: The amplitudes A/B must still be fit on IS-only data per walk-forward window.

**Rule:** Any statistic computed from price data that is subtracted from the prediction target MUST use only data available up to the prediction time. This applies to seasonal profiles, regression coefficients, and any derived features.

---

### C2. Prediction Horizon Misaligned with DAM Auction Mechanism

**Problem:** The current walk-forward predicts "next 24 hours from current timestamp" on a rolling basis. But CAISO DAM is a specific daily auction, not a rolling window.

**CAISO DAM mechanics:**
- Bid submission deadline: **10:00 PT Day-Ahead** for all 24 hours of the delivery day
- Virtual bidders (INC/DEC) must have their forecast **before 10:00 PT on Day D-1**
- Prices for HE01 through HE24 of Day D are all determined simultaneously
- CAISO publishes DAM results by ~13:00 PT Day D-1

**Consequences for our features:**
- `LMP_lag1` for HE01 of Day D is actually the LMP at 00:00 PT Day D — which is ~10 hours AFTER the trader submitted their bid at 10:00 PT Day D-1. **This feature is NOT available at decision time for early-morning hours.**
- `Load_lag1` has the same problem: the actual load at t-1 for HE19 of Day D is the load at HE18 of Day D — which is ~32 hours after the bid submission. **NOT available.**
- What IS available: CAISO publishes **day-ahead load forecasts** and **renewable generation forecasts** before 10:00 PT Day D-1.

**Fix:**
1. Restructure walk-forward to predict from a fixed daily anchor: 09:00 PT Day D-1 → all 24h of Day D
2. Replace `Load_lag1` and `Solar_lag1` with the CAISO day-ahead forecast values (available at bid time)
3. For LMP lag features: only `LMP` values from Day D-2 and earlier are valid at bid time. The latest available LMP at 09:00 PT Day D-1 is approximately HE08 of Day D-1 (lag ≥ 1h from current time)

**For our experiment specifically:** Since we don't have separate CAISO load forecast data (only actuals), we can approximate by using `Load_lag24` (same hour yesterday) instead of `Load_lag1`. Document this as a known limitation.

**Rule:** All features used in a DAM prediction model must be verified as available at the DAM bid submission time (10:00 PT Day-Ahead). Features derived from same-day actuals (load, solar, price at t-1) are NOT valid for hours of the delivery day.

---

## High Issues

### H1. Identical Features Across Arms Suppresses Decomposition Effect

**Problem:** The original design kept the same 32 features across all 3 arms, reasoning that "only the target should change." The reviewer identified that this actually undermines the comparison:

- Arm 2 subtracts seasonal from the target, but hour_sin/cos features remain → the model can learn to "undo" the subtraction, wasting capacity
- Arm 3 subtracts Net_Load response, but Net_Load_lag1 feature remains → same issue

**Fix:** Adapt features per arm:
- **Arm 1:** All 32 features (baseline)
- **Arm 2:** Remove hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos, is_weekend, is_peak (8 features removed — these correspond to what Tier 1 subtracted)
- **Arm 3:** Same as Arm 2, plus remove Load_lag1, Load_lag24, Load_roll24_mean, Solar_lag1, Net_Load_lag1 (5 more features removed — these correspond to what Tier 2 subtracted)
- **Arm 4 (new):** Same target as Arm 3, same feature removals, plus replace `LMP_lag*` features with `residual_lag*` (fully residualized features)

**Why this is more valid:** Each arm's features should only contain information NOT already captured in the pre-computed baseline. If the model has the same features it can "recover" the subtracted signal, negating the decomposition. By removing features corresponding to subtracted components, the model is forced to focus on the residual.

---

### H2. Structural Break (2024-09-06) Contaminates Tier 2 OLS

**Problem:** The fundamental response β (Net_Load → LMP slope) is estimated via OLS on the full training set. But the 2024-09-06 structural break (identified in our stationarity analysis — coinciding with battery storage exceeding 10GW) means the β likely changed:
- Pre-break: less battery → steeper supply curve → higher β
- Post-break: more battery → flatter curve → lower β

A single β computed over mixed pre/post data is biased for both regimes.

**Fix:**
1. Add `post_break = (timestamp >= "2024-09-06").astype(int)` as a feature in all arms
2. For Tier 2, fit separate β coefficients for pre-break and post-break periods
3. Since OOS (2025-10 onward) is entirely post-break, prioritize the post-break β

---

### H3. Diebold-Mariano Test Underpowered

**Problem:** 6-month OOS with 7-day retraining = 26 independent blocks. At 26 degrees of freedom, the DM test can only reliably detect RMSE differences of ~10-15%. A 5% improvement may not reach significance.

**Fix options:**
1. Extend OOS to 12 months (start from 2025-04) to double statistical power
2. Use block-bootstrap DM test with explicit autocorrelation correction
3. Report both point estimates AND confidence intervals
4. Acknowledge power limitations in the write-up

---

## Medium Issues

### M1. FFT 12h/8h Harmonics Missing from Feature Set

**Problem:** FFT analysis found significant energy at 12h (noon peak harmonic) and 8h (3rd harmonic) periods. Current features only encode 24h sin/cos.

**Fix:** Add to all arms' feature matrices:
```python
feat["hour_sin_12"] = np.sin(2 * np.pi * hour / 12)
feat["hour_cos_12"] = np.cos(2 * np.pi * hour / 12)
feat["hour_sin_8"]  = np.sin(2 * np.pi * hour / 8)
feat["hour_cos_8"]  = np.cos(2 * np.pi * hour / 8)
```

These capture the midday double-peak structure that a single 24h cycle misses.

---

### M2. OLS for Fundamental Response Ignores Nonlinearity

**Problem:** Net_Load → LMP relationship has R²=0.64, but the relationship is nonlinear: the supply curve is flat at low net load (cheap baseload) and steep at high net load (expensive peakers). A single linear β underestimates the response at high and low extremes.

**Fix:** Use piecewise linear regression with 2-3 breakpoints on net load. Breakpoints at:
- ~15,000 MW (below = baseload regime, flat supply curve)
- ~30,000 MW (above = peaker regime, steep supply curve)

Expected R² improvement: 0.64 → ~0.75-0.80.

Additionally, GARCH heteroscedasticity means OLS standard errors are invalid. Use WLS or HC3 robust standard errors.

---

### M3. Holiday Effects Missing from Tier 1

**Problem:** US federal holidays (Thanksgiving, Christmas, July 4th, etc.) have systematically different load patterns from both weekdays and weekends. This is a pure calendar effect (known years in advance).

**Fix:** Add `is_holiday` binary feature. The US federal holiday schedule is deterministic — fits cleanly into Tier 1.

---

## Additional Recommendations

### R1. Add Spike-Separated Evaluation

Report RMSE/MAE separately for `is_spike=0` (baseline hours) and `is_spike=1` (extreme events). Aggregate RMSE can mask regime-specific degradation.

### R2. Run Virtual Bidding Backtest Per Arm

Convert the abstract RMSE comparison into monetizable comparison by running all arms through `virtual_bidding_backtest.py`. Report PnL, Sharpe, win rate per arm.

### R3. Expanding vs Rolling Training Window

Test a **rolling 12-month** window as alternative to expanding window. Since OOS is entirely post-break, including pre-break data via expanding window may hurt model performance.

### R4. GARCH Conditional Variance as Feature

GARCH(1,1)-t α+β=0.810 means volatility is highly predictable. Add `ewma_vol` (or GARCH conditional sigma) as a feature in all arms — useful for both prediction and risk management.

---

## Revised Experiment Design (Post-Review)

```
Arm 1: y = LMP,              X = 全部36 features (加12h/8h harmonics + holiday)
Arm 2: y = LMP - Seasonal,   X = 去掉8个时间features
Arm 3: y = LMP - Seas - Fund, X = 再去掉5个负荷/太阳features
Arm 4: y = 同Arm3,            X = 同Arm3 + lag features残差化

Seasonal profile: 每个walk-forward窗口从train-only数据重新计算
Fundamental β: 分pre/post break拟合, piecewise linear
Walk-forward: 对齐DAM机制 (09:00 PT Day D-1 → all 24h of Day D)
Evaluation: LMP空间RMSE + DM test + spike-separated + per-regime + PnL backtest
```
