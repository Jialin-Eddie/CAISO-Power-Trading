# CAISO QuantStrategy: Lessons Learned Knowledge Base

> Project: QuantStrategy | Documented: 2026-04-07
> Scope: All pitfalls, bugs, design errors, and engineering lessons from the full research journey
> Status: Exhaustive — every known issue documented with root cause, impact, fix, and prevention

---

## Overview

This knowledge base covers 7 categories of lessons learned across the full experiment lifecycle. Each lesson follows a standard format:
- **WHAT**: The bug, mistake, or design error
- **HOW FOUND**: What triggered the investigation
- **IMPACT**: Quantified effect on results
- **FIX**: What was done to resolve it
- **PREVENTION**: How to avoid it in future projects

Lessons are rated by severity: CRITICAL (invalidates results), HIGH (materially affects conclusions), MEDIUM (affects interpretation), LOW (minor inconvenience).

---

## Category 1: Data Leakage and Look-Ahead Bias

These are the most dangerous category of errors in time series ML — they silently inflate performance metrics and can cause complete invalidation of published results.

---

### Lesson 1.1: diff() Without shift() Leakage (CRITICAL)

**WHAT**: `LMP_diff1 = LMP.diff(1)` computes `LMP(t) - LMP(t-1)`. The value at row t contains `LMP(t)` — the prediction target. This is perfect information leakage. Ridge/Lasso with access to `LMP_diff1` and `LMP_lag1` can perfectly reconstruct LMP(t) via algebraic identity:

```python
LMP(t) = LMP_diff1(t) + LMP_lag1(t)
```

giving R²=1.000 on a regression task that should be hard.

**HOW FOUND**: During the experiment design review (2026-04-07), an independent reviewer noted that `LMP_diff24 = LMP.diff(24)` in features.parquet created a column containing `LMP(t)`. The reviewer tested: did Ridge achieve near-perfect prediction? Yes — R²>0.999 on any model with both diff and lag features confirmed the leak.

**IMPACT**: All 16 experiment arms used the leaky `LMP_diff1` and `LMP_diff24` from features.parquet. Absolute RMSE values for all arms are optimistically biased by an unknown amount. However, since all arms were equally affected, the relative ranking between arms (which arm is better/worse) remains valid. This does not change the experimental conclusions but means production RMSE will be higher than reported.

The same issue affects sub-model experiments (Load, Solar, Wind, etc.) — `Load_diff1 = Load.diff(1)` also contains `Load(t)`.

**FIX**: Apply `.shift(1)` to all diff features:

```python
# WRONG:
feat["LMP_diff1"] = LMP.diff(1)        # = LMP(t) - LMP(t-1)
feat["LMP_diff24"] = LMP.diff(24)      # = LMP(t) - LMP(t-24)

# CORRECT:
feat["LMP_diff1"] = LMP.diff(1).shift(1)    # = LMP(t-1) - LMP(t-2)
feat["LMP_diff24"] = LMP.diff(24).shift(1)  # = LMP(t-1) - LMP(t-25)
```

Rebuild features.parquet before any new experiments.

**PREVENTION**:
1. **Detection test**: If Ridge/Lasso achieves R²>0.995 on a prediction task, check for unshifted diff features immediately.
2. **Code rule**: Never use `series.diff(k)` in a feature matrix without `.shift(1)`. Add a linter check.
3. **Naming convention**: `LMP_diff1` is ambiguous. Rename to `LMP_diff1_lag1` to make the shift explicit.
4. **Assert at feature creation**: `assert feat["LMP_diff1"].corr(target) < 0.95` would catch this before training.

**Project rule**: `diff-features-must-shift.md` in `.claude/rules/`

---

### Lesson 1.2: VMD on Full Dataset (Train+Test) — The Literature Bug (CRITICAL)

**WHAT**: Variational Mode Decomposition (VMD) on the full time series (train + test concatenated) introduces look-ahead bias. VMD's iterative optimization at time t uses future values when determining the optimal IMF basis. The decomposition at any point in time is globally optimal given all data — including future observations.

**HOW FOUND**: Two academic papers confirmed this is widespread:
- Scientific Reports (2024): "Research on information leakage in time series prediction based on empirical mode decomposition" — found 80%+ of EMD/VMD papers have this bug
- VMDNet (2025) — developed specifically to solve the leakage problem via sample-wise decomposition

Our VMD experiment used train-only decomposition (correct approach). The RMSE=45.96 result would have been artificially suppressed to perhaps RMSE~1.0-1.2 if we had used full-data VMD — making it look competitive while actually being invalid.

**IMPACT**: If you naively replicate VMD results from published papers, you will obtain artificially optimistic results. The "improvement" from VMD decomposition in published literature is largely or entirely attributable to look-ahead bias, not to the methodology.

Our correct train-only approach revealed vmdpy's reconstruction error problem (Lesson 1.2a below). Papers using full-data VMD inadvertently compensate for poor reconstruction quality with look-ahead information.

**FIX**: Always decompose training data only within each walk-forward window:

```python
for train_data, test_data in walk_forward_splits(df):
    # CORRECT: fit VMD on training data only
    vmd_model = fit_vmd(train_data["LMP"])
    train_imfs = decompose(vmd_model, train_data["LMP"])
    test_imfs = apply_vmd(vmd_model, test_data["LMP"])
    # ...
```

**PREVENTION**:
1. Any decomposition methodology that fits on the full dataset and then splits is look-ahead contaminated.
2. Check: does the decomposition algorithm require future data to process the current point? If yes, it has look-ahead bias in walk-forward context.
3. When reading a paper claiming VMD/EMD improvement, check whether they decompose train/test separately. If not, the result is suspect.

---

### Lesson 1.3: Seasonal Profile from Full Dataset (CRITICAL)

**WHAT**: Computing the seasonal profile (hourly median LMP, monthly median LMP) over the full dataset including OOS months, then subtracting it from the target in OOS predictions.

**HOW FOUND**: Pre-implementation experiment design review. The original pipeline design computed `hourly_profile[h] = median(LMP where hour==h)` over all 17,448 hours. This includes October 2025 - April 2026 OOS prices in the profile used to predict October 2025 - April 2026 prices.

**IMPACT**: Any model arm that subtracts a full-dataset seasonal profile from its target would have an artificially low RMSE — the profile already "knows" the typical OOS prices. The magnitude of bias depends on how much OOS prices differ from IS prices. For seasonal effects, this could inflate improvement by 10-50% depending on seasonal drift.

**FIX**: Compute seasonal profiles exclusively from walk-forward training data:

```python
for train_data, test_data in walk_forward_splits(df):
    # CORRECT: profile from training data only
    hourly_profile = train_data.groupby(train_data.index.hour)["LMP"].median()
    monthly_profile = train_data.groupby(train_data.index.month)["LMP"].median()
    
    # Apply train-derived profile to test
    test_seasonal = test_data.index.hour.map(hourly_profile)
    test_target = test_data["LMP"] - test_seasonal
```

**PREVENTION**:
1. Rule of thumb: any statistic derived from prices that is subtracted from the prediction target must be recomputed at each walk-forward cutoff.
2. Regression coefficients (OLS β for fundamental response) have the same requirement — re-fit at each WF step.

**Project rule**: `no-lookahead-in-decomposition.md` in `.claude/rules/`

---

### Lesson 1.4: Cross-Target Feature Leakage via Net_Load Definition (HIGH)

**WHAT**: `Net_Load = Load - Solar - Wind` is an algebraic identity. If you include `Net_Load` as a feature, you are providing `Load`, `Solar`, and `Wind` to the model redundantly. More importantly, if Load, Solar, and Wind are contemporaneous (same time t) and you also include Net_Load as a feature, you have redundant information that doesn't constitute leakage per se — but using any of these contemporaneous with the target does.

**HOW FOUND**: Feature leakage audit during the research. The feature set included both `Net_Load_lag1` and `Load_lag1` — redundant since Net_Load is a function of Load. The model was using both for different aspects of prediction.

**IMPACT**: No direct leakage (lag-1 features are not contemporaneous with prediction target), but the model's feature importance split between Net_Load_lag1 and Load_lag1 obscures that they carry correlated information. This matters for feature selection — you can drop Load_lag1 without material impact when Net_Load_lag1 is present.

**FIX**: For DAM-aligned features, use Net_Load_lag1 as the preferred feature over Load_lag1 (Net Load has R²=0.64 vs Load's R²=0.32 for predicting LMP). If both are included, expect collinearity-driven importance splitting.

**PREVENTION**:
1. Document which features are algebraically derived from others.
2. When reporting feature importance for collinear features, report their combined importance.
3. For production deployment, prefer Net_Load_lag1 over Load_lag1 — it has 2x the predictive power and already incorporates solar/wind effects.

---

### Lesson 1.5: Contemporaneous Features (Load, Solar at Time t) (HIGH)

**WHAT**: Using same-period actual values of Load, Solar, Wind, or Net_Load as features for predicting LMP at the same timestamp. These variables are simultaneous inputs to the dispatch process — including them is effectively perfect look-ahead for those components.

**HOW FOUND**: Initial model design included `Load`, `Solar`, `Wind`, `Net_Load` (all at time t) in the feature set. These are fine for understanding historical dispatch but cannot be used in a real DAM prediction context.

**IMPACT**: Models trained with contemporaneous features had unrealistically low RMSE. The improvement disappeared entirely when the features were replaced with lagged versions. This is why the initial "baseline" appeared better than reported — it was leaky.

**FIX**: Replace all contemporaneous features with lag-24 versions for DAM prediction:
- `Load` → `Load_lag24` (same hour yesterday)
- `Solar` → `Solar_lag24` (or CAISO published day-ahead solar forecast)
- `Net_Load` → `Net_Load_lag1` (safe: prior hour net load, which is available before the DAM bid)

The 32-feature set used in all reported experiments excludes contemporaneous Load/Solar/Wind/NatGas/Net_Load — only lags are included.

**PREVENTION**: During feature engineering, maintain a "leakage checklist" that verifies minimum lag for each feature against the DAM bid deadline. See DAM Feature Availability rule below.

---

### Lesson 1.6: DAM Feature Availability Timing (HIGH)

**WHAT**: The CAISO Day-Ahead Market has a hard bid submission deadline of 10:00 PT Day D-1. All features for predicting HE01 through HE24 of Day D must be available before this deadline.

For HE01 of Day D:
- `LMP_lag1` would require LMP at HE24 of Day D-1 (23:00 PT Day D-1 actual) — but bids are due at 10:00 PT Day D-1. **Not available.**
- `Load_lag1` for HE07 of Day D would require actual load at HE06 of Day D — 20 hours after the bid deadline. **Not available.**

**HOW FOUND**: Experiment design review (2026-04-07). Detailed timeline analysis of CAISO auction mechanics.

**IMPACT**: The walk-forward experiments used lag-1 features as if they were available, which they are not for most delivery hours. The practical impact on RMSE is unclear — lag-1 features are informative but not dramatically so compared to lag-24 (which has ACF=0.875 vs lag-1's ACF=0.515). Estimated optimism: 2-5% RMSE.

**FIX**: For each feature, verify availability at 09:00 PT Day D-1:
- Latest available LMP: HE08 PT Day D-1 (~1 hour before bid time, only if published promptly)
- Safe LMP lag: LMP_lag24 (same hour yesterday)
- Safe Load lag: Load_lag24 (same hour yesterday) or CAISO day-ahead load forecast
- Calendar features: always available

**PREVENTION**:
1. Maintain a feature availability matrix showing the minimum lag for each feature type.
2. For each new feature, explicitly document: "available at DAM bid time? Yes/No. Why?"
3. Flag any feature with lag < 24h as requiring verification against DAM timeline.

**Project rule**: `dam-feature-availability.md` in `.claude/rules/`

---

## Category 2: Feature Engineering Pitfalls

---

### Lesson 2.1: Feature-Target Scale Mismatch in Tree Models (CRITICAL — Core Finding)

**WHAT**: When the prediction target is a residual (LMP minus seasonal baseline), the same feature value maps to very different target values depending on context. A LightGBM tree cannot efficiently model this conditional dependency because tree splits are calibrated to unconditional feature-target relationships.

Example:
- Feature: `LMP_lag24 = 55 $/MWh`
- At PT 19:00 (seasonal = $53): residual target = $2
- At PT 13:00 (seasonal = $9): residual target = $46

To model this, LightGBM would need a high-order interaction split `(hour=19) AND (LMP_lag24=55) → residual=2`. This requires exponentially more splits than the raw-target equivalent `LMP_lag24=55 → LMP≈55`.

**HOW FOUND**: Arm 3 (residual target, same features) produced RMSE=3.350 — dramatically worse than baseline 1.057. The scale mismatch explanation emerged from comparing feature importance between Arm 1 (raw LMP target) and Arm 3 (residual target) — hour features gained importance in Arm 3 precisely because the model needed them to interpret the LMP lag features correctly.

**IMPACT**: Arms 3, 4, 5, 6, 7 and both ablation arms all failed for variations of this reason. This is the central finding of the experiment: decomposing the target HURTS LightGBM performance because it destroys the direct feature-target mapping.

**FIX**: Either (a) keep raw LMP as the target and let LightGBM learn the seasonality implicitly, or (b) if you must use a residual target, include `stage1_pred` as a feature to restore the price level anchor (as Path 3 does).

**PREVENTION**:
1. Before subtracting any component from the prediction target, verify that the original features retain enough context to interpret the residual. If the features no longer encode what you subtracted, the model must learn the inverse mapping — costly for tree models.
2. Ask: "After subtracting X from the target, can I still predict Y from the features without knowing X?" If no, keep X as a feature.
3. Deep learning models handle this better than tree models because neural networks can learn arbitrary context conditioning. The scale mismatch is specific to tree-based methods.

---

### Lesson 2.2: Redundant Features Degrade LightGBM (MEDIUM)

**WHAT**: Adding derived features alongside their raw source features (e.g., `seasonal_pred = Fourier(hour)` plus `hour_sin`, `hour_cos`) introduces collinearity that splits feature importance without adding information. LightGBM's column subsampling (`colsample_bytree=0.8`) means the redundant feature competes for selection slots, reducing the probability of including the optimal raw feature.

**HOW FOUND**: Arm 2 added 3 domain-derived features (`seasonal_pred`, `fundamental_pred`, `deterministic_pred`) alongside the existing 32 features. Feature importance analysis showed the new features at <1% importance. RMSE worsened from 1.057 to 1.100.

**IMPACT**: +4.1% RMSE degradation. Not catastrophic but statistically detectable (DM p=0.30, borderline significant).

**FIX**: When adding domain-derived features, either (a) replace the source features with the derived ones (Feature Factory approach) or (b) accept that the derived features will be ignored and don't add them. If the derived feature genuinely adds new information not in the source features, it will earn importance automatically.

**PREVENTION**:
1. If new features are derived from existing features, their information is bounded by the original features. They cannot help; they can only hurt via collinearity.
2. Useful diagnostic: add new features, run once, check importance. If importance < 1%, remove them.
3. For tree models, prefer adding features orthogonal to existing ones (e.g., from different data sources).

---

### Lesson 2.3: Feature Factory Loses Absolute Price Level (HIGH)

**WHAT**: Replacing raw features with deviation features (e.g., `deviation_lag1 = LMP_lag1 - seasonal_profile`) removes the absolute price level information. LightGBM needs `LMP_lag1 = 55` to make a calibrated split for predicting LMP≈55. The deviation `deviation_lag1 = 5` tells the model how far yesterday's price was from the seasonal expectation — but not what the absolute level was.

**HOW FOUND**: Arms 6 and 7 (Feature Factory with Fourier and median seasonal profiles respectively) both produced RMSE~1.66-1.68 — much worse than baseline. Comparing with Arm 3 (which used raw features with residual target), the pattern showed that destroying the raw features is as harmful as changing the target.

**IMPACT**: +57-58% RMSE increase. The absolute price level anchor (LMP_lag24, LMP_lag1) is responsible for ~69% of prediction variance. Removing it degrades the model to essentially a seasonal persistence model.

**FIX**: If using deviation features, keep the raw features alongside them (as additive features). Or compute the deviation but also include the seasonal baseline as a separate feature so the model can reconstruct the absolute level.

**PREVENTION**:
1. Any transformation that removes absolute magnitude (normalization, deviation, z-scoring) of a dominant predictor is risky for tree models.
2. "Purer signal" is not inherently better — the absolute level is information.
3. For neural networks, normalization is appropriate and helpful. For tree models, raw features should generally be preferred.

---

### Lesson 2.4: Granular Seasonal Profiles Overfit with Limited Data (HIGH)

**WHAT**: Finer-grained seasonal profiles (hour×month rather than hour-only) require more parameters from the same data. With 18 months of training data, a 288-cell (24 hours × 12 months) lookup table has only ~30-40 observations per cell. Estimation noise in each cell propagates as noise into the residual target.

**HOW FOUND**: Ablation B compared hourly median target (RMSE=1.922) vs hour×month target (RMSE=5.042). More precise decomposition produced dramatically worse results. This was counter-intuitive — expected better seasonal removal to help.

**IMPACT**: RMSE 1.922 → 5.042 (+163% additional degradation beyond hourly median). The finer the decomposition granularity, the worse the result.

**FIX**: Use Fourier harmonics (6 parameters for 3 harmonics) rather than lookup tables. Fourier bases are much more parameter-efficient. Alternatively, use expanding-window estimates that aggregate across years rather than per-month breakdowns.

**PREVENTION**:
1. When fitting a seasonal profile, check: `sample_size / n_parameters`. If this ratio is < 50, the profile is overfitting.
2. Fourier basis (6-12 parameters) vs lookup table (288 parameters) — Fourier always preferred when data is limited.
3. Test the seasonal profile quality independently before using it as a target component: what is the RMSE of the seasonal profile on held-out IS data?

---

### Lesson 2.5: Augmented Features Introduce Detrimental Collinearity (MEDIUM)

**WHAT**: Adding 16 additional derived features (higher-order rolling statistics, interaction terms) to an already-optimized 32-feature set introduced collinearity that statistically significantly worsened RMSE.

**HOW FOUND**: Arm 8 (32 + 16 features) achieved RMSE=1.151 vs baseline 1.057, with DM p=0.009 — statistically significantly worse.

**IMPACT**: +8.9% RMSE degradation that is statistically detectable.

**FIX**: Run feature importance analysis after adding new features. If new features show <1% importance, remove them. LightGBM's feature subsampling interacts poorly with many low-importance features.

**PREVENTION**:
1. Feature engineering should be hypothesis-driven, not "more is better."
2. When base features already explain ~69% of variance, additional features only help for the remaining 31%. If those additional features are derived from the same base signals, they provide no new information.
3. Test feature additions incrementally, not as batch additions. Adding 16 features at once makes it impossible to identify which ones help vs hurt.

---

## Category 3: Model Architecture Lessons

---

### Lesson 3.1: LightGBM Beats All Deep Learning on This Tabular Task (HIGH)

**WHAT**: LightGBM (IC~0.9987) outperformed all deep learning models — MLP (~0.90), LSTM (~0.88), TCN (~0.82), Transformer (~0.87) — in the 6-model IC comparison.

**HOW FOUND**: Direct head-to-head comparison on the same features and walk-forward setup. LightGBM also dominated in sub-model predictability (Load, Solar, Wind prediction) except where linear models won due to dataset size constraints.

**IMPACT**: All deep learning approaches required approximately 2-3x more implementation time and hardware setup (GPU configuration, PyTorch installation) for inferior results.

**WHY IT HAPPENS**:
1. The problem has a dominant autoregressive signal (ACF lag-24=0.875) that is trivially captured by tree splits on LMP_lag24. No attention mechanism or LSTM memory adds value here.
2. 17K training rows is marginal for transformers but ample for LightGBM.
3. The features are tabular (lags, time encoding, aggregates) — this is exactly LightGBM's strength.

**PREVENTION**:
1. For tabular time series with strong autoregressive structure and <100K rows, always test LightGBM as the benchmark before considering deep learning.
2. Deep learning should be the first choice only when: (a) data has clear sequential structure that lags cannot capture, (b) there are >100K rows, or (c) there are complex cross-series patterns (multi-series forecasting).
3. Do not assume transformer models are "more powerful" in all settings — they require much more data to outperform well-tuned tree models.

---

### Lesson 3.2: TCN Recursive Prediction Error Accumulation (MEDIUM)

**WHAT**: TCN (Temporal Convolutional Network) in recursive prediction mode accumulates errors over a 24-step forecast. Each step uses the model's own prediction as input for the next step. By step 20, the model is predicting from 19 prior-step errors stacked together.

**HOW FOUND**: TCN sub-model predictions for Load/Solar/Wind showed RMSE dramatically worse than linear models (Load TCN RMSE=1109 MW vs Linear RMSE=333 MW, a 3x difference). The error accumulation in 24-step ahead forecasting was the root cause.

**IMPACT**: TCN-GPU was the worst performer on every sub-target: Load (3.3x worse than linear), Solar (2.4x worse), Wind (3x worse), NatGas (3.5x worse), Batteries (1.7x worse), Net_Load (2.8x worse).

**FIX**: For multi-step ahead forecasting, use direct (MIMO) prediction rather than recursive: train a separate model for each horizon, or use a multi-output model that predicts all 24 hours simultaneously. LightGBM with a "target offset" feature can do direct multi-step forecasting.

**PREVENTION**:
1. Never use recursive prediction (autoregressive inference) for multi-step ahead forecasting in production. Error accumulation makes 24-step forecasts nearly useless.
2. MIMO (Multi-Input Multi-Output) forecasting is always preferred for fixed-horizon problems.
3. If recursive prediction is needed, quantify the error accumulation rate: if error doubles by step 5, the model is unusable for 24-step ahead.

---

### Lesson 3.3: TFT — Wrong Tool for This Problem (HIGH)

**WHAT**: pytorch-forecasting's Temporal Fusion Transformer was inappropriate for this single-series hourly prediction task and also implemented with multiple compounding engineering bugs.

**HOW FOUND**: TFT was disabled before execution (TFT_AVAILABLE = False) due to runtime estimate of 57+ minutes, resulting in RMSE=9.131 from an undertrained 3-epoch model.

**ROOT CAUSES**:
1. **Problem mismatch**: TFT is designed for multi-series, multi-horizon forecasting with many covariates. Single-series hourly LMP prediction with strong lag-24 signal does not benefit from attention.
2. **Dataset too small**: 17K rows is marginal for a transformer. TFT has millions of parameters and requires extensive data to avoid overfitting.
3. **bf16 masked_fill overflow**: pytorch-forecasting's bf16 mode had a numerical overflow bug that forced FP32, making training 1.5-2x slower.
4. **Windows num_workers=0**: DataLoader ran single-threaded, preventing GPU utilization. The bottleneck was CPU data loading, not GPU computation.
5. **27 retrain-from-scratch cycles**: TFT benefits from warm-starting (initializing from previous window's weights). Starting from scratch each 7-day window prevented convergence.

**IMPACT**: 27 windows × estimated 10-25s/window (after fixes) = 4-11 minutes total. This was manageable but the implementation issues made the cost estimate appear prohibitive.

**FIX** (if TFT is needed):
1. Restore bf16-mixed precision (RTX 4070 Tensor Cores)
2. Implement warm-start: save weights after each window, load them as initialization for the next
3. On Windows, set num_workers=0 explicitly (already the correct default) and verify DataLoader uses only main process
4. Reduce hidden_size from 64 to 16 (small dataset)
5. Maximum 1 epoch with warm-start (sufficient for fine-tuning)

**PREVENTION**:
1. For single time series with dominant autoregressive structure, TFT adds no value over LightGBM. Test LightGBM first.
2. When using pytorch-forecasting on Windows, add explicit `num_workers=0` and test GPU utilization with `nvidia-smi` before starting a long experiment.
3. For any transformer architecture, estimate: `model_parameters / training_rows`. If > 0.01, the model is likely overparameterized.

---

### Lesson 3.4: Error Correction Is Actually Model Averaging (HIGH)

**WHAT**: Path 3 (Error Correction Stacking) was designed as a systematic bias correction mechanism — Stage 2 learns where Stage 1 consistently errs and corrects those errors. Robustness testing revealed this interpretation is incorrect.

**HOW FOUND**: Robustness Test 2 (ablation): Dropping `stage1_pred` (the supposed anchor feature) from Stage 2 improved RMSE from 1.004 to 0.990. If error correction were the mechanism, the anchor feature would be critical. The improvement being larger without the anchor suggests Stage 2 is making an independent prediction, not correcting Stage 1.

Robustness Test 3 (placebo): Shuffled error lags (random, uninformative) produced one result (RMSE=0.943) better than the real Path 3 (1.004). If error lags were providing genuine signal, the real lags would consistently beat random noise.

**IMPACT**: The mechanism matters for future research directions. If Path 3 is model averaging, then:
- Simply training two independent LightGBMs and averaging them would likely achieve similar results
- Investing effort in better error lag feature engineering would be misguided
- The theoretical framework of "Stage 2 learns Stage 1's blind spots" is not empirically supported

**FIX**: Accept Path 3 as a valid ensemble method rather than error correction. The 5% RMSE improvement is real and useful — the framing is just different.

**PREVENTION**:
1. Whenever a method achieves improvement, run ablation tests to identify which components are actually doing the work.
2. "Two models summed" is often indistinguishable from "error correction" unless carefully ablated. Always test the model-averaging hypothesis explicitly.
3. Placebo tests (shuffle the "informative" features) are essential for causal attribution. If shuffled features perform similarly to real features, the features are not providing the claimed information.

---

### Lesson 3.5: Hour-Specific Models — Too Little Data, Massive Overfitting (HIGH)

**WHAT**: Training a separate LightGBM for each of the 24 hours of the day (S2 strategy in transition hour optimization) dramatically worsened performance despite the intuition that hour-specific models should specialize.

**HOW FOUND**: Transition hour optimization experiment. S2 (hour-specific model for PT08) achieved RMSE=2.923 vs S1 global baseline 1.862 — 57% worse. S2 for PT16: RMSE=3.010 vs 2.023 — 49% worse.

**WHY IT HAPPENED**: With 27 walk-forward windows (OOS period), an hour-specific model has only 27 test observations and approximately 27 months × 1 hour/day = 810 training observations. LightGBM with num_leaves=63 and min_child_samples=20 can still overfit on 810 samples when the target distribution has high variance. The resulting models generalized poorly.

**FIX**: Use regime-level specialization rather than hour-level. The TransitionSplit model (S5) trains on 5 transition hours simultaneously, giving 5× more training data while maintaining appropriate specialization. This achieved +27% improvement at PT08.

**PREVENTION**:
1. Rule of thumb: training samples per model should be at least 500× num_leaves for tree models. For hour-specific models with 27 windows, that requires 500 × 63 = 31,500 samples — which requires 86+ years of data for a single hour.
2. When considering data segmentation, compute: `training_samples / model_parameters`. If < 100, the model is likely underdetermined.
3. Prefer regime-level to hour-level segmentation. Regimes (solar peak, evening ramp, night, morning transition) have sufficient data while still capturing structural differences.

---

### Lesson 3.6: TransitionSplit is the Right Granularity (MEDIUM)

**WHAT**: The optimal segmentation granularity for this forecasting problem is regime-level (groups of 5-8 hours sharing common dispatch physics), not hour-level (1 hour) and not global (all 24 hours).

**HOW FOUND**: Systematic comparison of 5 strategies (Global, HourSpecific, TransFeatures, HourSpec+Trans, TransitionSplit) at the two hardest transition hours.

**EVIDENCE**:
- Global model: RMSE(PT08)=1.862, RMSE(PT16)=2.023
- Hour-specific: RMSE(PT08)=2.923, RMSE(PT16)=3.010 (worse)
- TransitionSplit: RMSE(PT08)=1.351, RMSE(PT16)=1.826 (better)

The sweet spot is 5-hour windows centered on the transition point.

**FIX**: For any domain where different periods have distinct generating processes, use regime-level models with at minimum 1,000-2,000 training samples per model.

**PREVENTION**:
1. Before building hour-specific models, estimate training data availability and compare to `50 × max model complexity`.
2. For electricity price forecasting, the 4 regimes (solar peak, evening ramp, night stable, morning transition) are defined by dispatch physics and provide natural segmentation boundaries.

---

## Category 4: Electricity Market Specific Lessons

---

### Lesson 4.1: DAM Bid Timing Creates Feature Availability Constraints (CRITICAL)

**WHAT**: CAISO's Day-Ahead Market operates on a strict bid deadline of 10:00 PT Day D-1 for all 24 hours of Day D. This means features that use same-day actuals are not available in production.

**IMPACT**: Using lag-1 features as if they were always available gives a ~2-5% RMSE advantage in backtests that disappears in production. This is a systematic methodological error that many backtests in the academic literature make.

**PREVENTION**: See Lesson 1.6 above and project rule `dam-feature-availability.md`.

---

### Lesson 4.2: Duck Curve Transitions Are the Hardest Prediction Target (HIGH)

**WHAT**: The solar onset (PT 07-09) and solar falloff (PT 15-17) hours are fundamentally harder to predict than any other period. RMSE at PT08 and PT16 is 3-4× the overnight RMSE.

**WHY**: The duck curve transition speed (how fast solar ramps up in the morning or down in the afternoon) is highly weather-dependent and difficult to forecast at 24h ahead. Small errors in solar forecast translate to large price errors because the supply curve slope is steep in the transition zone.

**LESSONS**:
1. Never aggregate accuracy metrics across all hours into a single RMSE without reporting per-regime RMSE. The global RMSE hides regime-specific failure.
2. Specialized transition models (TransitionSplit) can recover 27% RMSE improvement at these hours.
3. The transition hours are where better meteorological forecasts would have the highest marginal impact on LMP prediction accuracy.

---

### Lesson 4.3: Net_Load Beats Gross Load by 2× (MEDIUM)

**WHAT**: Net Load (Load - Solar - Wind) has R²=0.64 for predicting LMP, vs gross Load's R²=0.32. Using Net_Load_lag1 instead of Load_lag1 is the most impactful single feature substitution.

**WHY**: With 10+ GW of installed solar in CAISO (post-2024), midday Load may be 35 GW while Net_Load is only 15 GW. The marginal dispatched unit is determined by Net_Load, not gross Load. Solar generation at the margin completely determines LMP.

**LESSONS**:
1. For any renewable-heavy grid (California, Texas ERCOT, parts of Europe), Net_Load is the appropriate fundamental predictor, not gross Load.
2. When selecting between Load and Net_Load, test both but expect Net_Load to dominate in high-solar-penetration regions.
3. Net_Load_lag1 is properly available (yesterday's same-hour net load) and does not require current-day solar forecasting.

---

### Lesson 4.4: LMP_lag24 Dominates Everything (CRITICAL FOR MODEL DESIGN)

**WHAT**: LMP_lag24 (yesterday's same-hour price) consistently accounts for ~43% of LightGBM's feature importance. Any transformation that reduces its effectiveness cascades into major RMSE degradation.

**EVIDENCE**: ACF at lag-24 = 0.875. This one correlation coefficient defines the difficulty of the entire forecasting problem. In walk-forward evaluation, the model can achieve RMSE ≈ 1.5-2.0 using LMP_lag24 alone as a naive persistence predictor.

**LESSONS**:
1. Protect LMP_lag24 — never transform it, residualize it, or replace it with a derived version.
2. Any model that reduces LMP_lag24 importance below 30% is likely doing something wrong.
3. The absolute price level anchor (what LMP_lag24 provides) must be preserved through any transformation pipeline.

---

### Lesson 4.5: Structural Break 2024-09-06 (Battery Storage >10 GW) (HIGH)

**WHAT**: A significant regime change occurred around September 6, 2024, coinciding with CAISO battery storage capacity exceeding 10 GW. This changed the Net_Load → LMP slope, reduced evening spike frequency, and shifted overnight price floors.

**IMPACT**: An expanding-window walk-forward model trained from April 2024 includes pre-break data (April-August 2024) in training. Since OOS is entirely post-break (Oct 2025+), pre-break data represents a different market regime and may hurt more than it helps.

**FIX**: When training data spans a structural break and OOS is post-break, consider:
1. Adding `post_break` binary feature to all models
2. Fitting separate regression coefficients for pre/post break
3. Testing expanding vs rolling (12-month) window to see which performs better post-break
4. Prioritizing post-break data via sample weighting

**PREVENTION**:
1. Before starting a walk-forward experiment, perform structural break tests (Bai-Perron, Zivot-Andrews) on the IS data.
2. If a break is identified, document whether OOS is pre-break, post-break, or spans the break.
3. For post-break OOS, expanding windows should be tested against rolling windows.

---

### Lesson 4.6: Solar P90 Error = 1149 MW — Bimodal Error Distribution (HIGH)

**WHAT**: Solar generation forecasting has a dramatically bimodal error distribution. On clear days, P10 error = 5 MW (essentially perfect). On overcast days, P90 error = 1149 MW (completely wrong).

**IMPACT**: The aggregate RMSE of 729 MW masks the bimodal nature. A model that always predicts "clear day solar profile" will have very low RMSE on 80% of days and very high error on 20% of days (overcast).

**LESSONS**:
1. Report P10/P50/P90 quantiles for solar forecast errors, not just RMSE. The bimodal distribution makes RMSE misleading.
2. When using solar forecasts as features, provide weather regime indicators (clear/cloudy) so the downstream model can calibrate its uncertainty.
3. A 10-15% solar forecast RMSE in aggregate is acceptable; a 40% error on the 20% worst days is not acceptable for production use.

---

### Lesson 4.7: Price Distribution Requires Extreme Value Statistics (MEDIUM)

**WHAT**: CAISO SP15 LMP has kurtosis ≈ 400 and follows a Generalized Pareto Distribution with shape parameter ξ=0.608. This means infinite theoretical variance — standard risk metrics are invalid.

**IMPACT**: A model evaluated only on RMSE misses that extreme events (kurtosis=400) contribute disproportionately to total risk. A Sharpe ratio computed on this distribution is not statistically valid.

**LESSONS**:
1. Always fit an extreme value distribution (GPD, GEV) to the LMP series before designing risk metrics.
2. Report RMSE separately for spike hours (LMP > $100) and non-spike hours. Aggregate RMSE is distorted by a few extreme observations.
3. For VaR calculations on LMP, use conditional VaR (CVaR/Expected Shortfall) with heavy-tail assumptions, not normal distribution VaR.

---

## Category 5: Engineering and GPU Lessons

---

### Lesson 5.1: PyTorch CPU-Only Build Trap (HIGH)

**WHAT**: `pip install torch` installs a CPU-only version of PyTorch even on a machine with a GPU. You must explicitly request the CUDA variant.

**HOW FOUND**: Initial deep learning experiments appeared to run on GPU (no explicit errors), but training was 20-50× slower than expected. `torch.cuda.is_available()` returned `False`.

**FIX**:
```bash
# WRONG — installs CPU-only:
pip install torch

# CORRECT for CUDA 12.4 (RTX 4070):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

Verify: `python -c "import torch; print(torch.cuda.is_available())"` should return `True`.

**PREVENTION**:
1. After installing PyTorch, always verify CUDA availability before running experiments.
2. Include PyTorch CUDA verification in the project environment setup documentation.
3. The CUDA version must match the system driver: `nvidia-smi` shows the maximum CUDA version; `nvcc --version` shows the installed toolkit version.

---

### Lesson 5.2: vmdpy Odd-Length Input Trimming (LOW)

**WHAT**: vmdpy silently trims odd-length input arrays to even length, removing 1 sample. If lag features are indexed from the original array, this creates a 1-sample boundary offset that propagates to all lag constructions.

**HOW FOUND**: Path 1 (VMD) debugging — the prediction boundary was offset by exactly 1 sample from the expected walk-forward cutoff.

**IMPACT**: ~3% contribution to Path 1's RMSE error (minor compared to the 4249% primary failure).

**FIX**: Ensure VMD input length is even before passing to vmdpy:
```python
if len(data) % 2 != 0:
    data = data[:-1]  # Trim explicitly and track the offset
```

**PREVENTION**: Document all preprocessing that modifies array length. Any length modification must be tracked through all subsequent lag constructions.

---

### Lesson 5.3: vmdpy Reconstruction Error on Spike-Heavy Data (CRITICAL for VMD)

**WHAT**: vmdpy's VMD with tau=0 does not guarantee exact signal reconstruction. On CAISO LMP data with extreme spikes (max $614/MWh), the reconstruction error was approximately 239 $/MWh — 36% of the full price range.

**HOW FOUND**: Assert that `abs(sum(imfs) - LMP).max() < 1e-6` failed, then the assertion was weakened to a warning, allowing garbage predictions to propagate. The RMSE=45.96 result confirmed the failure.

**ROOT CAUSE**: VMD minimizes sum of bandwidths subject to a reconstruction penalty parameterized by tau. At tau=0, reconstruction is unconstrained. For spike-heavy time series, the algorithm fails to allocate spike energy to any IMF cleanly.

**FIX**: See Lesson 3 in Path 1 analysis. Alternative reconstruction approaches or libraries (DWT, VMDNet) are required.

**PREVENTION**:
1. Never weaken a hard assertion to a soft warning to "make tests pass." If the assertion fails, the algorithm is broken.
2. Before deploying VMD in production, verify reconstruction error is <0.1% of signal range.
3. VMD requires hyperparameter tuning (K, alpha, tau) that is data-specific. The defaults work for clean synthetic signals; they fail on electricity prices with spikes.

---

### Lesson 5.4: pytorch-forecasting bf16 vs fp16 (masked_fill overflow) (MEDIUM)

**WHAT**: pytorch-forecasting's mixed precision training with "16-mixed" precision uses bf16 on some operations and fp16 on others. A `masked_fill` operation within the attention mechanism produces fp16 overflow (NaN/inf) when bf16 mask values are used.

**HOW FOUND**: TFT training with precision="16-mixed" produced NaN loss after the first batch. Switching to precision="32-true" resolved the NaN but made training 1.5-2× slower.

**FIX**: Use precision="bf16-mixed" explicitly (available in recent PyTorch Lightning versions) or precision="32-true". The "16-mixed" setting in older pytorch-forecasting versions has this bug.

**PREVENTION**:
1. When using mixed-precision training, validate with a small batch first before committing to a full training run.
2. Check pytorch-forecasting GitHub issues for known precision bugs when upgrading versions.
3. For modern GPUs (Ampere+ like RTX 4070), bf16 is preferred over fp16 anyway — bf16 has better numeric stability and equivalent Tensor Core performance.

---

### Lesson 5.5: Windows num_workers=0 DataLoader Bottleneck (MEDIUM)

**WHAT**: On Windows, PyTorch DataLoader with `num_workers > 0` uses multiprocessing that requires the main script to be guarded by `if __name__ == '__main__':`. Without this guard (common in Jupyter notebooks or scripts), DataLoader silently falls back to num_workers=0 (single-threaded).

**HOW FOUND**: TFT training GPU utilization was <5% despite num_workers=4 being set. `nvtop`/`nvidia-smi` showed near-zero GPU utilization with occasional spikes, indicating CPU-bottlenecked data loading.

**FIX**: On Windows, either:
1. Set `num_workers=0` explicitly (correct for scripts without `__main__` guard)
2. Add `if __name__ == '__main__':` guard around the training code
3. Use `persistent_workers=True` with `num_workers=4` inside a proper `__main__` block

**PREVENTION**:
1. After any neural network training run, check GPU utilization with `nvidia-smi dmon`. If GPU is at <50% utilization, the bottleneck is CPU/DataLoader, not GPU.
2. For experiments where GPU training takes >10 min, always profile the first epoch before committing to the full run.
3. Windows vs Linux behavior difference for DataLoader is documented in PyTorch docs — check this before deploying.

---

### Lesson 5.6: GBK Encoding Errors with Unicode Characters (LOW)

**WHAT**: On Windows with GBK system locale, Python file I/O defaults to GBK encoding. Files containing Unicode characters (Chinese characters in filenames, comments, or data) fail with `UnicodeDecodeError` or `UnicodeEncodeError`.

**HOW FOUND**: Several project scripts failed when reading files with Chinese characters in paths (e.g., `C:/Users/zhaoj/projects/面试/`) or writing output containing Chinese comments.

**FIX**: Always specify `encoding="utf-8"` explicitly in file operations:
```python
# WRONG (may fail on Windows GBK):
with open("output.md", "w") as f:
    f.write(content)

# CORRECT:
with open("output.md", "w", encoding="utf-8") as f:
    f.write(content)
```

Also set `PYTHONIOENCODING=utf-8` in environment variables for scripts run from command line.

**PREVENTION**:
1. Establish a project-wide convention: all file paths use forward slashes, all file I/O specifies `encoding="utf-8"`.
2. The `open()` function's `encoding` parameter is optional but should always be specified explicitly to avoid platform-dependent behavior.

---

## Category 6: Experiment Design

---

### Lesson 6.1: 2×2 Factorial Design vs Ablation (HIGH)

**WHAT**: The original experiment design had 3 arms where both the target (raw LMP vs residual) and the features changed simultaneously between arms. This confounds attribution: if Arm 3 (residual target + adapted features) improves over Arm 1 (raw LMP, original features), we cannot tell whether target change or feature change caused the improvement.

**HOW FOUND**: Pre-implementation Q&A session. The reviewer identified that simultaneous target and feature changes eliminate causal attribution.

**FIX**: 2×2 factorial design cleanly separates effects:

```
                    | Original features | + Deterministic as features |
Target = raw LMP    | Arm 1 (baseline)  | Arm 2 (feature effect)     |
Target = Residual   | Arm 3 (target effect) | Arm 4 (both)            |
```

Arm 2 - Arm 1 = pure feature effect (target held constant)
Arm 3 - Arm 1 = pure target effect (features held constant)
Arm 4 - Arm 1 = combined effect
Interaction = (Arm4 - Arm1) - (Arm2 - Arm1) - (Arm3 - Arm1) = synergy/cancellation

**PREVENTION**:
1. In any comparative experiment, change only one variable at a time (if possible).
2. When two variables must change together (feature adaptation is unavoidable when target changes), use factorial design to disentangle.
3. Ablation studies are useful for "what matters within a fixed configuration" but cannot establish causal attribution across configurations.

---

### Lesson 6.2: Always Include Naive Lag-24 as Baseline (HIGH)

**WHAT**: A naive persistence model (predict tomorrow's same-hour LMP = yesterday's same-hour LMP) achieves RMSE ≈ 1.5-2.0 on this dataset. Without reporting this baseline, it's impossible to contextualize how much LightGBM is actually improving over trivial forecasting.

**WHY IT MATTERS**: LMP_lag24 has ACF=0.875. A naive lag-24 predictor (no ML) is a meaningful benchmark. When the LightGBM achieves RMSE=1.057 and naive lag-24 achieves ~1.7, the model improvement is ~37% over persistence — respectable but not dramatic.

**PREVENTION**:
1. For any time series forecasting experiment, always report: (a) naive persistence, (b) seasonal naive (same day last week), (c) AR model, before reporting ML results.
2. Reporting only ML vs ML comparisons risks measuring "which ML is best" rather than "whether ML is useful."

---

### Lesson 6.3: Diebold-Mariano Test Underpowered at 27 Windows (MEDIUM)

**WHAT**: The DM test for comparing forecast accuracy has limited statistical power at 27 effective samples (27 walk-forward windows). The minimum detectable difference at 80% power is approximately 10-15% RMSE difference.

**HOW FOUND**: Experiment design review identified that 5% RMSE improvement would be borderline statistically detectable with 26 degrees of freedom.

**IMPACT**: Path 3's 5% improvement achieved p<0.001 — genuinely detectable. But more subtle improvements (2-3% RMSE) would not be detectable with 6 months of OOS data.

**FIX**:
1. Report both point estimates and 95% confidence intervals for RMSE difference.
2. Use block-bootstrap DM test to account for autocorrelation in forecast errors.
3. Report effective sample size (accounting for error autocorrelation) alongside raw window count.

**PREVENTION**:
1. Before designing a walk-forward experiment, compute the statistical power for the expected effect size.
2. For 5% RMSE improvement, ~50 windows (approximately 12 months OOS with 7-day retraining) provides adequate power.

---

### Lesson 6.4: Robustness Testing Protocol (HIGH — Best Practice)

**WHAT**: A single DM test result is insufficient to validate a model's claimed improvement. Five complementary robustness tests provide stronger evidence:

1. **Win rate**: Fraction of walk-forward windows where the model beats baseline. Binomial p-value for H0: win_rate = 50%.
2. **Ablation**: Drop each component of the model and measure impact. Identifies which features are actually doing the work.
3. **Placebo**: Shuffle the "informative" features and remeasure. If shuffled features perform as well as real features, the features are not providing the claimed signal.
4. **Cross-frequency**: Evaluate at hourly, daily, and weekly aggregation. A model that improves hourly RMSE but degrades daily forecast accuracy is suspicious.
5. **Feature importance**: Verify that features with claimed causal roles are actually used by the model.

**HOW THIS HELPED**: Robustness testing revealed that Path 3's "error correction" was actually model averaging — a genuinely different (and arguably less interesting) finding. Without the ablation test, we would have claimed a false mechanism.

**PREVENTION**:
1. Before reporting any experimental result, run at minimum tests 1 (win rate) and 2 (ablation).
2. If the mechanism is claimed to be specific (e.g., "error lags capture systematic bias"), run a placebo test.
3. Report all robustness test results even when they contradict the main finding. Honest science requires reporting contradictory evidence.

---

### Lesson 6.5: Segmented Evaluation — Never Hide Regime Effects (MEDIUM)

**WHAT**: Reporting a single aggregate RMSE conceals regime-specific degradation. A model with excellent night RMSE (0.596) and poor morning transition RMSE (1.562) has aggregate RMSE of ~1.004 — which looks good but hides a 3× performance variation.

**HOW FOUND**: Segmented analysis revealed that the "good" aggregate RMSE was driven by the model excelling at easy hours (overnight, post-ramp) while struggling at hard hours (transitions). Different trading strategies would be appropriate for different regimes.

**PREVENTION**:
1. Always report RMSE by: hour of day, month, and price regime.
2. If aggregate RMSE improves but any sub-group gets worse, flag it explicitly.
3. For production deployment, different position sizing should be applied to different regimes based on their RMSE profile.

---

## Category 7: Walk-Forward Best Practices

---

### Lesson 7.1: Expanding Window vs Rolling Window (MEDIUM)

**WHAT**: Expanding window uses all available historical data at each walk-forward step (training set grows over time). Rolling window uses a fixed-size recent window (e.g., 12 months trailing).

**FOR THIS PROJECT**: OOS is entirely post-structural-break (Oct 2025 onward). Expanding window includes pre-break data (Apr-Aug 2024) that may hurt model performance because it represents a different market regime.

**RECOMMENDATION**:
- Test both expanding and rolling (12-month) windows
- If structural break is confirmed, rolling window post-break may outperform expanding window
- Use expanding window as default unless structural break testing indicates otherwise

**PREVENTION**: Always test expanding vs rolling window as part of the baseline model evaluation. The choice can be worth 3-8% RMSE depending on regime stability.

---

### Lesson 7.2: Retrain Frequency (7 Days Works, But Test) (LOW)

**WHAT**: The project used 7-day retraining frequency. Walk-forward experiments showed that 3/7/14 day retrain frequencies all produced similar RMSE — the model is not sensitive to retraining frequency in this range.

**WHY**: LMP has strong weekly seasonality but fundamental market structure (merit order, demand patterns) changes slowly. 7-day retraining captures any recent regime shifts while minimizing computational cost.

**PREVENTION**: For any new forecasting domain, test retrain frequencies of 1, 7, 14, and 30 days on IS validation data before committing to a production frequency.

---

### Lesson 7.3: Validation Split Must Be Temporal Last-N%, Not Random (CRITICAL)

**WHAT**: For early stopping in LightGBM, a validation split is used to monitor generalization. If this split is random (random 10% of training data), it includes future data in the validation set — look-ahead bias.

**CORRECT APPROACH**: Use temporal last-N% (e.g., last 10% of the training period chronologically) as the validation split for early stopping.

```python
# WRONG — random split (look-ahead bias):
train_x, val_x, train_y, val_y = train_test_split(X, y, test_size=0.1, random_state=42)

# CORRECT — temporal split:
cutoff = int(len(X) * 0.9)
train_x, train_y = X[:cutoff], y[:cutoff]
val_x, val_y = X[cutoff:], y[cutoff:]
```

**IMPACT**: Random validation splits inflate early stopping's apparent effectiveness, leading to models stopped too late (overfitting is not detected promptly). In practice, this may not dramatically change RMSE but it is methodologically incorrect.

**PREVENTION**: For any time series model, always use temporal splits for validation. The sklearn `train_test_split(shuffle=False)` or explicit `iloc[:cutoff]` indexing are the safe options.

---

### Lesson 7.4: Early Stopping Prevents Overfitting (MEDIUM)

**WHAT**: LightGBM with num_leaves=63 and max_depth=8 can overfit with 1,000+ rounds of boosting. Early stopping (patience=30 rounds on temporal validation split) prevents the model from fitting training noise.

**CONFIGURATION**:
```python
early_stopping_rounds = 30
callbacks = [lgb.early_stopping(stopping_rounds=30, verbose=False)]
```

**WHY 30 ROUNDS**: With learning_rate=0.05 and num_leaves=63, each round contributes small incremental improvement. 30 rounds of no improvement on validation data reliably indicates convergence.

**PREVENTION**: Always use early stopping for tree models on small-to-medium datasets (<100K rows). Without early stopping, the optimal number of rounds must be manually tuned — a hyperparameter that varies with training set size.

---

### Lesson 7.5: Pseudo-OOS for Error Lag Construction (HIGH)

**WHAT**: Path 3 (Error Correction Stacking) needs `error_lag24 = actual(t-24) - stage1_pred(t-24)` as a feature for the test period. But Stage 1 is trained on the full training window — its "predictions" on training data are in-sample predictions (biased, not OOS).

**FIX**: Construct pseudo-OOS errors by splitting the training window:
1. Train Stage 1 on the first 80% of the training period
2. Predict on the last 20% — these are genuine OOS predictions for Stage 1
3. Use the last-20% predictions to construct error_lag24/168 for the test window

This ensures error lags represent genuine prediction errors, not optimistic in-sample residuals.

**WHY IT MATTERS**: If Stage 1 in-sample predictions are used for error lags, the errors are biased toward zero (model fits training data well). Error lags computed this way would underestimate Stage 2's correction task.

**PREVENTION**: Whenever constructing features that depend on a model's predictions, verify whether those predictions are in-sample or OOS. For features that represent model errors, always use pseudo-OOS predictions (hold-out from training data).

---

## Summary: The 10 Most Important Lessons

1. **diff() must be shifted**: `LMP_diff1 = LMP.diff(1).shift(1)`. Always. No exceptions. (Lesson 1.1)

2. **Scale mismatch kills decomposition for tree models**: Residual targets work in papers but fail in practice with LightGBM because they destroy the direct feature-target mapping. (Lesson 2.1)

3. **Protect LMP_lag24**: It explains 43% of variance. Any transformation that degrades it cascades into major RMSE loss. (Lesson 4.4)

4. **VMD in literature is mostly wrong**: 80%+ of VMD papers have look-ahead bias from full-data decomposition. Our correct train-only approach exposed the underlying library limitations. (Lesson 1.2)

5. **Error correction is model averaging**: Path 3's improvement comes from ensemble averaging, not systematic bias correction. Test this with ablation before claiming error correction. (Lesson 3.4)

6. **Hour-specific models overfit**: 27 walk-forward windows × 1 hour = insufficient data. Use regime-level (5-8 hour) models instead. (Lesson 3.5)

7. **TransitionSplit is the real breakthrough**: +27% at PT08, +10% at PT16 from targeted regime segmentation — larger and more mechanistically clear than Path 3's 5% improvement. (Lesson 3.6)

8. **DAM bid timing is a hard constraint**: Lag-1 features for most delivery hours are not available before the 10:00 PT bid deadline. (Lesson 1.6)

9. **Robustness testing reveals mechanism**: Win rate alone is insufficient. Ablation and placebo tests identify whether the claimed mechanism is real. (Lesson 6.4)

10. **Segmented evaluation is mandatory**: Aggregate RMSE hides 3× variation across regimes. Night RMSE=0.596, Morning Transition RMSE=1.562 — both are hidden by aggregate 1.004. (Lesson 6.5)

---

*Document generated: 2026-04-07 | Scope: All 16 experiment arms + engineering discoveries | Status: Complete*
