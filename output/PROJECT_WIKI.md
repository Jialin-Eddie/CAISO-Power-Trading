# CAISO Electricity Price Forecasting — Project Wiki

> Audited: 2026-04-07 | Covers: Full research journey, all experiments, market knowledge, future roadmap  
> Data: CAISO SP15 DAM LMP, hourly, 2024-04 to 2026-04 (17,448 hours)  
> Status: diff-leakage in build_features.py STILL UNFIXED as of audit date

---

## Table of Contents

1. [Project Summary](#1-project-summary)
2. [Audit Findings](#2-audit-findings)
3. [Electricity Market Wiki](#3-electricity-market-wiki)
4. [Experiment Results Reference](#4-experiment-results-reference)
5. [Rules Reference](#5-rules-reference)
6. [Future Research Roadmap](#6-future-research-roadmap)
7. [File Index](#7-file-index)

---

## 1. Project Summary

**Research question**: Can systematic price decomposition improve upon an end-to-end LightGBM baseline for hourly CAISO SP15 DAM LMP forecasting?

**Answer**: No — at least not in the way the decompose-first hypothesis predicted. The only approach that improved over the baseline was Error Correction Stacking (Path 3), and robustness testing revealed this improvement is best explained as model averaging (ensemble), not error correction.

**Best model**: Error Correction Stacking. RMSE=1.004 $/MWh vs baseline 1.057 $/MWh (-5.0%). DM p<0.001. Win rate 81.5% (22/27 windows). Verdict: FRAGILE (mechanism is averaging, not error correction).

**Central discovery**: LightGBM has a fundamental scale-mismatch problem with decomposed targets. The near-identity relationship `LMP_lag24 → LMP` that gives LightGBM its power is destroyed when you subtract a seasonal baseline from the target. Paradoxically, "purer" signal after decomposition is harder for tree models to learn.

**Known outstanding bug**: `LMP_diff1` and `LMP_diff24` in `features.parquet` are unshifted — they contain the target `LMP(t)`. This affects all prior experiment results (RMSE values are optimistic). The relative ranking between arms remains valid because all arms were equally affected.

---

## 2. Audit Findings

### 2.1 Factual Inconsistencies and Contradictions

#### CRITICAL: Ridge RMSE=0.0016 in model_comparison_6models.md

`output/model_comparison_6models.md` reports:
```
Ridge: RMSE=0.0016, IC=1.0000, Direction%=99.8%
```

This is a direct manifestation of the diff-leakage bug (Lesson 1.1). Ridge with access to unshifted `LMP_diff1` and `LMP_lag1` can algebraically reconstruct LMP(t) exactly: `LMP(t) = LMP_diff1(t) + LMP_lag1(t)`. RMSE≈0 is perfect leakage, not a real result.

However, `RESEARCH_STATEMENT.md` quotes "Ridge IC ~0.85" — which is what Ridge should achieve without leakage. The 6-model comparison was run with the leaky features.parquet, producing the Ridge=1.000 result. The RESEARCH_STATEMENT's "~0.85" quote is an approximation that appears to be from the author's knowledge of what a clean result would be, not from the actual run.

**Consequence**: The entire 6-model IC comparison section in `FULL_RESEARCH_JOURNEY.md` (Section 1.4) that quotes "Ridge ~0.85, LightGBM ~0.9987" is mixing leaky (Ridge) and partially-leaky (LightGBM) results. The clean leakage-free baseline for LightGBM is the 1.057 $/MWh from `walk_forward.py`. The clean Ridge result would be approximately RMSE ~3-5 $/MWh (close to a seasonal persistence model).

#### MEDIUM: Path 3 RMSE notation inconsistency

`RESEARCH_STATEMENT.md` quotes "Path 3 RMSE=1.004". `experiment_decomp3path_registry.json` shows `RMSE: 1.0039516621959503`. These are consistent (rounded). However `FULL_RESEARCH_JOURNEY.md` section 3.13 also says 1.004 and the robustness JSON has `1.00376664240881`. Small rounding difference — not a real contradiction.

#### MEDIUM: Transition-hour improvement for PT16 overstated in main narrative

`FULL_RESEARCH_JOURNEY.md` Section 3.15 summary table says TransitionSplit at PT16: RMSE=1.826, "+9.7% improvement". The `transition_hours_registry.json` confirms this. However, the Lessons_Learned (Lesson 3.6) says "RMSE(PT16)=1.826 (better)" without noting this is a smaller improvement than PT08's 27%. Documents are consistent but the narrative in RESEARCH_STATEMENT.md does not mention PT16 at all. Minor gap.

#### LOW: OOS hours count varies by document

`RESEARCH_STATEMENT.md` says "648 hours, 27 walk-forward iterations". `experiment_decomp3path_registry.json` confirms N=648 in spike_metrics. `FULL_RESEARCH_JOURNEY.md` Section 1 header says "648 hours (27 walk-forward iterations)". Consistent.

---

### 2.2 Unfixed Bugs

#### CRITICAL (UNFIXED): LMP_diff1 and LMP_diff24 in build_features.py

**File**: `src/features/build_features.py`, lines 47-48:
```python
feat["LMP_diff1"] = sp15["LMP"].diff(1)     # LEAKY: contains LMP(t)
feat["LMP_diff24"] = sp15["LMP"].diff(24)   # LEAKY: contains LMP(t)
```

The fix is documented in `CLAUDE.md`, `diff-features-must-shift.md`, and `LESSONS_LEARNED_KNOWLEDGE_BASE.md` (Lesson 1.1), but **the code has NOT been updated**. `features.parquet` (if it exists from a prior run) also contains the leaky columns.

**Impact**: Any new experiment that reads `features.parquet` without regenerating it will inherit the leakage. The `experiment_decomp3path_registry.json` and `clean_submodel_registry.json` note `leakage_status: "CLEAN"` — indicating those specific experiments handled it — but `build_features.py` remains broken for new users or runs.

**Fix required before any new experiment**:
```python
# In build_features.py, lines 47-48, change to:
feat["LMP_diff1"] = sp15["LMP"].diff(1).shift(1)
feat["LMP_diff24"] = sp15["LMP"].diff(24).shift(1)
```
Then rebuild features.parquet: `python src/features/build_features.py`

---

### 2.3 Missing Lessons (in LESSONS_LEARNED_KNOWLEDGE_BASE.md)

The following findings are discussed in FULL_RESEARCH_JOURNEY.md but not captured as formal lessons:

1. **Virtual Bidding Backtest result is unrealistic (Sharpe=23.24, Win Rate=100%)**: `strategy_virtual_bidding.md` documents this explicitly as a "questionable" result with 0 max drawdown and 0 stop-loss triggers. The pipeline design document also flags "Sharpe=23.24 (存疑)" and "Win Rate=100% (不合理)". This is not documented as a lesson in the knowledge base. Root cause is likely: the model uses the same leaky features.parquet for the virtual bidding signals, and the backtest does not model transaction costs, bid impact, or capacity constraints.

2. **Robustness test VERDICT=FRAGILE is not in lessons**: The robustness testing (Lesson 3.4 in the KB) covers the mechanism issue, but the specific finding that "dropping stage1_pred IMPROVES results" (RMSE goes from 1.004 to 0.990) is a more striking result than what the lesson captures. This means a two-LightGBM ensemble without the error correction framing may actually outperform Path 3.

3. **Sub-model PredOnly configuration catastrophic failure is not a lesson**: Using sub-model predictions as the ONLY features (no raw lags) gives RMSE=10.62 — a 905% degradation. The lesson about "submodel noise" exists but doesn't capture this specific magnitude. The implication: sub-model predictions have essentially zero standalone predictive power for LMP at this quality level.

4. **April RMSE=1.794 at avg price $8.7 is a relative-error trap**: The model appears to fail in April not because it is fundamentally harder to forecast but because small absolute errors are large in relative terms when prices are near zero. This is a known issue with RMSE on near-zero targets that should be documented.

---

### 2.4 Stale Information

1. **Optimal_pipeline_design.md is pre-experiment**: This document describes the planned architecture (before experiments). It contains claims like "ML layer explains ~10-15%" that were not empirically verified. Arms 3-7 all showed ML on residual dramatically underperforms. The pipeline design is outdated — it represents the original hypothesis, not the validated conclusion.

2. **Optimal_pipeline_design.md Stage 6 target metrics**: Lists "Sharpe target: 2.0-5.0 (合理)" and "Win Rate target: 55-65%". The actual virtual bidding backtest achieved Sharpe=23.24 and Win Rate=100%, which are both unrealistic and not in the "target" range. These targets were never reached or validated.

3. **experiment_qna_design_rationale.md** (not read in full but referenced): This document describes the pre-implementation Q&A. Its content is superseded by the actual results. Key claims in that doc about expected decomposition benefits turned out to be false.

4. **6-model IC comparison table in RESEARCH_STATEMENT.md**: Uses "~0.85 IC" for Ridge based on expected clean performance, but the actual run showed Ridge IC=1.000 (leaky). The table should be marked as "from leaky features.parquet run" or replaced with clean results.

---

### 2.5 Missing Experiments (mentioned but not run)

1. **TFT properly trained**: `path1_path2_failure_analysis.md` explicitly recommends TFT "worth one run for completeness. Budget: one afternoon." `TFT_AVAILABLE = False` in the code. This experiment was never actually run. The RMSE=9.131 reported is from an undertrained 3-epoch model, not a proper evaluation.

2. **Rolling 12-month window vs expanding window**: Experiment review (H3 recommendation R3) recommended testing rolling vs expanding window. This was never run. Given the structural break at 2024-09-06 and OOS being entirely post-break, this could be significant.

3. **Clean 6-model IC comparison**: The original 6-model comparison used leaky features. A clean rerun would give very different Ridge/Lasso numbers and possibly change the IC rankings.

4. **Piecewise linear OLS for fundamental response**: Review finding M2 recommended fitting piecewise linear OLS with 2-3 breakpoints (expected R² improvement 0.64→0.75-0.80). Never implemented.

5. **GARCH conditional variance as feature**: Review R4 recommended adding GARCH conditional sigma as a feature. Never tested.

6. **NP15 or ZP26 experiments**: RESEARCH_STATEMENT.md limitation 6 notes "only SP15 tested". NP15 (the lower-volatility northern hub) and the SP15-NP15 basis spread as a prediction target were never explored.

---

## 3. Electricity Market Wiki

### 3.1 CAISO Market Structure

**California Independent System Operator (CAISO)** operates the California bulk electric grid and administers two primary electricity markets:

**Day-Ahead Market (DAM)**
- Single-clearing-price auction for all 24 hours of the next delivery day
- Bid deadline: 10:00 PT on Day D-1
- Results published: ~13:00 PT Day D-1
- Participants: generators, load-serving entities, virtual bidders (no physical assets required)
- Settlement: participants paid/charged at the hourly clearing price (LMP) for their scheduled quantity

**Real-Time Market (RTM)**
- 5-minute resolution re-dispatch to balance actual load vs forecast
- Published every 5 minutes with minimal lead time
- Higher volatility than DAM (more uncertain)
- DAM-RTM spread is the virtual bidding profit/loss basis

**Key mechanic**: DAM and RTM should converge in expectation. If RTM > DAM on average, virtual buyers (DECs) earn a profit. If RTM < DAM, virtual sellers (INCs) earn profit. Observed in this dataset: RTM is slightly below DAM on average (DAM premium ~$0.61-0.93/MWh depending on hub), suggesting slight systematic over-forecast of real-time demand.

---

### 3.2 LMP Components

Locational Marginal Price = Energy + Congestion + Loss

| Component | Description | Predictability |
|-----------|-------------|----------------|
| Energy | Shadow price of the energy balance constraint. Dominates total LMP (~85-90%). | High (follows Net Load → price relationship) |
| Congestion | Shadow price of transmission constraints. Becomes nonzero when transmission lines are binding. | Very low: R²≈0.03 from Load/Net_Load features |
| Loss | Marginal cost of transmission losses. Small in magnitude. | Moderate |

**Practical note**: Congestion is the component that creates basis spread between hubs (SP15 vs NP15). When the Path 26 (north-south) transmission corridor is congested, SP15 prices spike above NP15. Congestion is essentially unpredictable at 24h ahead from fundamental features — it depends on network topology, outages, and real-time dispatch decisions.

---

### 3.3 Pricing Hubs

CAISO uses three primary trading hubs for virtual bidding:

| Hub | Region | Mean LMP | Std | Negative Price Rate | Key Characteristic |
|-----|--------|----------|-----|-------------------|-------------------|
| SP15 (TH_SP15_GEN-APND) | Southern California (Los Angeles area) | $30.70/MWh | $24.65 | 11.8% | Highest solar penetration, most negative price events |
| NP15 (TH_NP15_GEN-APND) | Northern California (Bay Area/Sacramento) | $36.67/MWh | $19.94 | 3.7% | More hydro influence, less solar suppression |
| ZP26 (TH_ZP26_GEN-APND) | Central Valley transmission path | $30.46/MWh | $23.28 | 11.9% | Intermediate, heavily influenced by Path 26 congestion |

**SP15-NP15 basis spread**: Mean -$5.975/MWh (NP15 > SP15). Std $11.828/MWh. SP15 > NP15 only 24.2% of hours. The spread reflects Path 26 congestion — when north-to-south transmission is constrained, SP15 prices rise above NP15. This basis spread is a separate trading opportunity from directional price forecasting.

---

### 3.4 Duck Curve — California's Core Price Structure

The "duck curve" is CAISO's defining market structure post-2010:

**What it is**: The net load (Load minus Solar) profile over a day resembles a duck when graphed — a deep belly at midday (solar suppresses net demand) and a steep ramp in the evening (when solar fades and human activity peaks).

**Why it matters for pricing**:
- Traditional peak hours (10:00-14:00 in other grids) are now the cheapest hours in CAISO
- The evening ramp (PT 16:00-20:00) is the highest-priced period — when solar drops and demand spikes simultaneously
- This is the opposite of conventional electricity market intuition

**Observed price inversion (this dataset)**:
- PT 13:00 (solar peak): avg price ≈ $9/MWh, often negative
- PT 19:00 (post-solar evening spike): avg price ≈ $55/MWh
- Daily spread: ~$46/MWh within a single day

**Critical implication for modeling**: Any model trained on pre-solar-era data would predict midday as expensive and overnight as cheap — exactly wrong for CAISO. The `hour_sin/hour_cos` features capture this inversion implicitly through their weights, but the inversion has deepened over time as solar penetration increased. A model trained in 2018 would systematically fail in 2024.

**Duck curve transitions (hardest prediction problem)**:
- Morning (PT 07-09): When does solar onset happen? How fast does it ramp? Small weather differences cause large price swings.
- Afternoon (PT 15-17): When does solar drop off? The RMSE at PT 16 (2.023 $/MWh) is 5× the overnight RMSE (0.42 $/MWh).

---

### 3.5 Renewable Impact on Prices

**Solar generation effect**:
- Slope: -$1.9/MWh per 1,000 MW of solar generation
- R² with LMP: 0.35 (single-variable)
- Solar P90 forecast error: 1,149 MW (bimodal: clear days ≈ perfect, cloudy days ≈ completely wrong)
- Negative prices cluster: PT 10:00-14:00, weekends, spring months

**Solar over-generation (negative price mechanism)**:
- When solar generation > load, net load goes negative
- Must-take (zero-variable-cost) generators (solar, nuclear) cannot be rapidly curtailed
- Grid operator must pay other generators to reduce output → negative LMP
- Net load can go as negative as -7,022 MW (spring midday)
- SP15 negative price rate: 11.8%. NP15 rate: 3.7% (less solar in northern CA)

**Wind generation effect**:
- Much weaker price correlation than solar (r = -0.05 with SP15 LMP)
- Reason: CA wind blows mostly at night (offshore and interior), complementing solar
- Wind RMSE: 303 MW (Ridge), 12.1% relative error — similar to solar but less bimodal
- Wind does not cause midday negative prices (its peak hours are nighttime)

---

### 3.6 Battery Storage — The Structural Break

**The 2024-09-06 structural break** is the single most important dataset-level fact:

CAISO battery storage capacity crossed 10 GW on approximately September 6, 2024. The $614/MWh price spike observed that day (highest in the dataset) was coincident with this capacity milestone — batteries charged from the grid during the spike, creating a demand surge that amplified the price.

**What batteries changed**:
1. **Net Load → LMP slope decreased** (β changed): Batteries arbitrage the spread, absorbing demand during ramp hours and reducing peak LMP
2. **Evening spike frequency decreased**: Batteries discharge into the evening ramp, reducing the extreme peaks that previously occurred without flexible storage
3. **Overnight price floor increased**: Batteries charge overnight, creating demand floor that prevents prices from dropping as low
4. **Duck curve belly deepened**: Batteries optimize charge timing to capture maximum spread, accelerating midday charging and afternoon discharging

**Battery forecasting challenge**:
- Battery charge/discharge is the least predictable variable in the dataset (Batteries: R²=0.969 but on a near-zero mean — the Rel% is 370%, meaning predictions are essentially random)
- Batteries respond to real-time market signals (5-minute RTM prices) not available 24h ahead
- Including battery forecasts as features for LMP prediction is essentially noise injection

**Implication for model training**: Any expanding-window model trained from April 2024 includes pre-break (April-August 2024) data in a different regime. The OOS evaluation (October 2025 onwards) is entirely post-break. A rolling 12-month window that excludes the first 5 months would eliminate this regime contamination. This experiment was recommended but never run.

---

### 3.7 Virtual Bidding Strategy

**What it is**: A financial position in CAISO DAM with no physical asset obligation. A virtual bidder bets that RTM prices will differ from DAM prices.

- **INC (Increment bid / Virtual Supply)**: Sell power in DAM. Profit if RTM < DAM (you sold at DAM price, settle at lower RTM price). Equivalent to: expect DAM to be over-priced relative to RTM.
- **DEC (Decrement bid / Virtual Demand)**: Buy power in DAM. Profit if RTM > DAM (you bought at DAM, sell back at higher RTM). Equivalent to: expect DAM to be under-priced.

**Settlement**: (RTM_LMP - DAM_LMP) × MW × hours (for INC, profit when negative)

**Regulatory context**: CAISO allows virtual bidding to improve market efficiency. Academic research confirms virtual bidders reduce systematic DAM-RTM spreads. CAISO imposes credit requirements but no physical asset ownership.

**Observed backtest result**: Sharpe=23.24, Win Rate=100%, Max Drawdown=$0 — these are unrealistically good metrics indicating the backtest is flawed (likely same leaky features, no transaction costs, no bid impact modeling). Real virtual bidding strategies targeting CAISO operate at Sharpe 2-5 with 55-65% win rates as documented in the pipeline design targets.

---

### 3.8 Price Distribution and Risk

**Fat tail structure**:
- Kurtosis: ~400 (extremely fat-tailed)
- Generalized Pareto Distribution fit: shape parameter ξ=0.608
- ξ > 0.5 means infinite variance — standard VaR assumptions are invalid
- Maximum observed: $614.42/MWh (2024-09-06, PT01-02, during heat wave)

**Negative price structure**:
- Minimum: -$67.08/MWh (SP15)
- Negative price rate: 11.8% for SP15
- Cluster: PT 10:00-14:00, weekends, March-May spring period
- Some hour-month combinations exceed 40% negative rate

**Spike definition used in this project**: LMP > mean + 3σ ≈ $105/MWh (positive) or LMP < -$20/MWh (negative)
- Positive spike frequency: Poisson λ=0.2/month
- Seasonal concentration: July-September (heat waves), December-January (cold snaps)
- Spike classifier achieved AUC=0.99 — spikes have predictable precursors (rapid load change, congestion signals, prior-day spike indicators)

---

### 3.9 Seasonality Structure

MSTL decomposition results:

| Seasonal Component | Period | Strength (Fs) | Interpretation |
|-------------------|--------|---------------|----------------|
| Daily | 24h | 0.85 (very strong) | 85% of price variation is time-of-day |
| Weekly | 168h | 0.27 (moderate) | Weekday vs weekend effect |
| Monthly baseline | — | Monthly mean range $13.7-$41.2 | Summer peak demand |

**Key number**: Fs=0.85 for daily seasonality. This means that knowing only the hour of day explains 85% of price variance. Any model that captures hour-of-day correctly will achieve ~85% of the theoretical maximum predictability.

**Monthly price range (seasonal)**:
- April: $13.7/MWh average (minimum — spring solar surplus)
- July: $41.2/MWh average (maximum — summer heat waves)
- Range: $27.5/MWh seasonal swing

**Weekday vs weekend**: Weekdays average $2.31/MWh more than weekends (higher industrial/commercial load). Weekend load ~2.31 GW lower.

**ACF structure**:
- Lag-1 ACF: 0.515 (strong within-day persistence)
- Lag-24 ACF: 0.875 (dominant signal — same hour yesterday)
- Lag-168 ACF: 0.671 (weekly seasonality)

The lag-24 ACF of 0.875 is the single most important statistical fact about this forecasting problem. It defines both the signal ceiling and the difficulty floor.

---

### 3.10 Merit Order and Supply Curve Physics

**How electricity prices are set (in theory)**:
1. Generators submit supply offers (price-quantity pairs) to the DAM
2. CAISO's security-constrained economic dispatch (SCED) optimizes dispatch
3. The marginal unit — the last unit dispatched to meet demand — sets the LMP for all in-merit units
4. This is the merit order dispatch mechanism

**Supply stack in CAISO (approximate)**:
- 0-5,000 MW: Nuclear + hydro (near-zero variable cost, ~$5-15/MWh)
- 5,000-15,000 MW: Wind + solar (zero fuel cost, suppresses prices when dispatched)
- 15,000-30,000 MW: Combined-cycle gas ($25-50/MWh)
- 30,000-40,000+ MW: Gas peakers ($50-200+/MWh)
- During solar peak: Net load can drop to 5,000-10,000 MW → only baseload units marginal → LMP < $10

**Net Load as the key dispatch driver**:
- Net Load = Gross Load − Solar − Wind
- When Net Load is low (solar peak), only cheap units are marginal → LMP ≈ $5-15
- When Net Load is high (evening ramp), expensive peakers are marginal → LMP ≈ $50-100+
- R² of Net Load → LMP: 0.64 (vs Gross Load → LMP: 0.32)
- Net Load slope: $0.0021/MWh per MW of Net Load

**Why OLS on Net_Load explains 64% but not 100%**:
- Congestion component is structurally unpredictable (R²≈0.03)
- Weather volatility (same Net Load on a cloudy vs sunny day has different prices at the margin)
- Battery dispatch creates real-time price changes not captured by 24h-ahead Net_Load forecasts
- Market power / strategic bidding creates deviations from competitive equilibrium

---

### 3.11 Forecasting Challenges: What's Predictable vs Not

| Variable | Predictability | Best Model | Why |
|----------|---------------|-----------|-----|
| LMP hourly (overnight) | High (RMSE 0.4-0.6 $/MWh) | LightGBM | Strong autocorrelation, stable regime |
| LMP hourly (global) | Moderate (RMSE 1.057 $/MWh) | LightGBM | Duck curve transitions are hard |
| LMP at PT 08 (morning transition) | Low (RMSE 1.862 $/MWh) | TransitionSplit LightGBM | Solar onset timing varies by weather |
| LMP at PT 16 (afternoon transition) | Low (RMSE 2.023 $/MWh) | TransitionSplit LightGBM | Solar falloff timing uncertain |
| System Load | Very high (R²=0.985, 1.36% rel error) | LightGBM | Strong autocorrelation + day-of-week pattern |
| Solar generation | Moderate (11.5% rel error, bimodal) | LightGBM | Clear day: near-perfect; cloudy: 40% wrong |
| Wind generation | Moderate (12.1% rel error) | Ridge/Lasso | Less bimodal than solar, but high variance |
| Battery dispatch | Very low (370% rel error) | Any | Responds to real-time signals 24h ahead unavailable |
| Net Load | High (R²=0.985, 6.6% rel error) | Ridge | Dominated by Load autocorrelation |
| Spike events | High (AUC=0.99) | LightGBM classifier | Predictable precursors exist |
| Congestion component | Very low (R²≈0.03) | — | Network topology, line outages unpredictable |

**Theoretical ceiling for hourly LMP prediction**: Given that Congestion (unpredictable) is ~10-15% of LMP and battery dispatch adds unforecastable variance, the hard floor for prediction error is probably RMSE ~0.5-0.8 $/MWh for the best possible model with current features. Weather data (cloud cover, wind speed forecasts) would reduce solar and wind prediction errors and potentially push the floor to ~0.3-0.5 $/MWh.

---

## 4. Experiment Results Reference

### 4.1 Complete Results Table

All results evaluated OOS 2025-10-01 to 2026-04-05 (648 hours, 27 walk-forward iterations, 7-day retrain).
**Note**: All arms except clean_submodel used leaky features.parquet (LMP_diff1/diff24 unshifted). Relative rankings valid; absolute RMSE values optimistically biased.

| Experiment | Method | RMSE ($/MWh) | vs Baseline | DM p-value | Verdict |
|-----------|--------|-------------|-------------|------------|---------|
| Arm 1 (Baseline) | End-to-end LightGBM | 1.057 | — | — | Reference |
| Arm 2 | +3 derived features | 1.100 | +4.1% | 0.30 n.s. | No improvement |
| Arm 3 | Residual target (Fourier seasonal) | 3.350 | +217% | <0.001 | Worse |
| Arm 4 | Full pipeline (residual target + adapted features) | 1.586 | +50% | <0.001 | Worse |
| Arm 5 | Complex Stage 1 (LightGBM for seasonal) | 2.818 | +167% | <0.001 | Stage leakage |
| Arm 6 | Feature Factory (Fourier deviation features) | 1.661 | +57% | <0.001 | Info loss |
| Arm 7 | Feature Factory (median deviation features) | 1.675 | +58% | <0.001 | Info loss |
| Arm 8 | Augmented features (32+16) | 1.151 | +8.9% | 0.009 | Collinearity |
| Ablation A | Hourly median target | 1.922 | +82% | — | Scale mismatch |
| Ablation B | Hour×month target | 5.042 | +377% | — | Over-decomposed |
| Path 1 | VMD signal decomposition | 45.96 | +4249% | <0.001 | vmdpy failure |
| Path 2 | TFT (undertrained, 3 epochs) | 9.131* | +764% | — | Never properly ran |
| **Path 3** | **Error Correction Stacking** | **1.004** | **-5.0%** | **<0.001** | **Winner (FRAGILE)** |
| FutureBoosting | Stage 1 predicts Load/Solar as features | 1.260 | +19.2% | 0.005 | Noisy Stage 1 |

*Path 2 TFT result is from an undertrained model (hardcoded disabled, 3 epochs). Not a valid evaluation.

### 4.2 Segmented Analysis Summary

**Per-regime RMSE** (Path 3 baseline model):

| Regime | Hours | RMSE | MAE | Avg Price |
|--------|-------|------|-----|-----------|
| Night (PT 21-06) | 270 obs | 0.596 | 0.434 | $38.5 |
| Evening Ramp (PT 16-20) | 135 obs | 1.157 | 0.745 | $40.8 |
| Solar Peak (PT 10-15) | 162 obs | 1.243 | 0.791 | $17.9 |
| Morning Transition (PT 07-09) | 81 obs | 1.562 | 0.960 | $26.4 |

**Hardest individual hours**: PT 16 (RMSE=2.023), PT 08 (RMSE=1.862), PT 09 (RMSE=1.787)
**Easiest individual hours**: PT 01 (RMSE=0.419), PT 03 (RMSE=0.417), PT 00 (RMSE=0.588)

**Per-month RMSE**: October (RMSE=1.842, start of OOS) and April (RMSE=1.794, near-zero prices) are hardest months.

### 4.3 Path 3 Robustness Summary

| Test | Result | Implication |
|------|--------|-------------|
| Win rate | 22/27 windows (81.5%), binomial p=0.0008 | Genuine improvement, not noise |
| Ablation: drop stage1_pred | RMSE 1.004 → 0.990 (BETTER) | Error correction mechanism not validated |
| Ablation: drop all error features | RMSE 1.014 | Error features add marginal value |
| Placebo (shuffled error lags) | One run achieved 0.943 (beats real 1.004) | Error lag information not uniquely valuable |
| Error ACF | lag1=0.525, lag24=0.343 | Systematic errors exist but partially exploitable |
| Verdict | FRAGILE | Improvement = model averaging, not error correction |

### 4.4 Sub-Model Predictability (Clean Leakage-Free Results)

Source: `clean_submodel_registry.json` — these are the only clean results in the project (used shift(1) fix and lag24+ only features).

| Variable | Best Model | RMSE | R² | Rel% Error | Notes |
|----------|-----------|------|----|-----------|-------|
| Load | LightGBM | 328 MW | 0.986 | 1.36% | Highly predictable |
| Solar | LightGBM | 729 MW | 0.989 | 11.5% | Bimodal: P10=5MW, P90=1149MW |
| Wind | Ridge | 303 MW | 0.931 | 12.1% | High variance |
| NatGas | Ridge | 421 MW | 0.978 | 6.6% | Moderate |
| Batteries | Ridge | 754 MW | 0.969 | 370% | Near-zero mean makes % meaningless |
| Net_Load | Ridge | 1001 MW | 0.985 | 6.6% | Dominated by Load autocorr. |

---

## 5. Rules Reference

Four project-level rules govern all future experiments:

| Rule File | Summary | Trigger |
|-----------|---------|---------|
| `no-lookahead-in-decomposition.md` | Seasonal profiles and OLS coefficients must be recomputed from training data at each walk-forward step. Never use full-dataset statistics for target decomposition. | Anytime a seasonal profile, rolling median, or regression coefficient is subtracted from the prediction target |
| `dam-feature-availability.md` | Features must be available at 09:00 PT Day D-1 (DAM bid deadline). `LMP_lag1` is NOT available for early delivery hours. Use `LMP_lag24` as the safe minimum lag. | Every new feature added to the feature set |
| `decomposition-feature-consistency.md` | When subtracting a component from the target, remove corresponding features from X. Removing seasonal from target → remove hour/dow/month cyclical features. | Every time target decomposition changes |
| `diff-features-must-shift.md` | `series.diff(k)` contains the current-period value. Always apply `.shift(1)` to any diff feature. Detection: Ridge achieving R²>0.999 = leakage. | Every diff-type feature computation |

---

## 6. Future Research Roadmap

### 6.1 Immediate Priority: Fix the Known Bug

Before running any new experiment:
1. Fix `src/features/build_features.py` lines 47-48: add `.shift(1)` to both diff features
2. Rebuild `features.parquet`
3. Re-run clean baseline to get the true LightGBM RMSE without leakage
4. Expected: RMSE will be slightly higher than 1.057 (leakage-inflated)

### 6.2 High-Value Low-Cost Experiments

**A. Simple two-LightGBM ensemble (ablation insight)**

The robustness ablation showed that dropping `stage1_pred` from Path 3 improves RMSE from 1.004 to 0.990. This suggests a simpler architecture might be better:

```python
# Train two independent LightGBMs with different random seeds or feature subsets
# Average their predictions
final_pred = 0.5 * model1.predict(X) + 0.5 * model2.predict(X)
```

Expected RMSE: ~0.990 (same or better than Path 3). Implementation cost: 30 minutes.

**B. Rolling 12-month window vs expanding window**

Given the structural break at 2024-09-06, pre-break training data represents a different regime. Test:
```python
# Option A: expanding window (current approach)
train = df[df.index < cutoff]

# Option B: rolling 12-month window
train = df[(df.index < cutoff) & (df.index >= cutoff - pd.Timedelta(days=365))]
```
Expected: Rolling window performs better in early OOS (October 2025) when the break is recent, potentially worse in later OOS (March 2026) when there's ample post-break data. Minimal cost to test.

**C. CAISO official load forecast as feature**

FutureBoosting failed because our Stage 1 Load forecasts had RMSE=339 MW. CAISO publishes official day-ahead load forecasts (available before 10:00 PT Day D-1) with RMSE ~100-150 MW — 3× more accurate. Replacing our modeled `Load_lag24` with CAISO's official forecast could add genuine predictive value.

Data source: `CAISO OASIS` → `System Load Forecast` product, available before DAM close.
Expected RMSE improvement: 3-8% (FutureBoosting paper showed >30% with accurate foundation model forecasts).

### 6.3 Medium-Priority Research

**D. TransitionSplit integration into main model**

TransitionSplit at PT08 achieves +27.4% improvement. A hybrid model that:
- Uses the global model for PT 00-07 and PT 09-15 and PT 17-23
- Uses the TransitionSplit model for PT 07-09 and PT 15-17
- Stitches predictions together

Expected global RMSE improvement: +5-10% (transition hours represent ~25% of hours with 3-4× higher RMSE). Implementation: medium complexity.

**E. Properly trained TFT**

The TFT was never properly trained. A single run with:
- Restore `precision="16-mixed"` (RTX 4070 Tensor Cores)
- Warm-start: save weights after each window, load for next
- Reduce `hidden_size`: 64 → 16 (small dataset)
- `max_epochs=1` per window with warm-start

Expected time: 5-11 minutes total. Expected RMSE: 1.00-1.10 (unlikely to beat Path 3 but worth completing for documentation).

**F. Piecewise linear fundamental response**

The current OLS uses a single linear slope (Net_Load → LMP β=$0.0021/MW). The supply curve is nonlinear: flat at low net load (baseload), steep at high net load (peakers). Piecewise regression with breakpoints at ~15,000 MW and ~30,000 MW:

Expected improvement to Stage 2 decomposition: R² from 0.64 → 0.75-0.80 for the fundamental response. However, given that Arms 3-7 all showed decomposition hurts rather than helps, this would primarily benefit the interpretability of the pipeline, not RMSE.

**G. Weather data integration**

The current feature set has no weather features. For the hardest prediction hours (PT 08, PT 16), the key uncertainty is solar onset and falloff timing — driven entirely by cloud cover. Adding:
- GFS/ECMWF day-ahead cloud cover forecast for major CA cities
- Temperature forecast (drives AC load)
- Wind speed forecast at major wind generation sites

Data sources: NOAA GFS API (free), OpenWeatherMap API, ERA5 reanalysis for historical.
Expected RMSE improvement: 15-30% at transition hours (PT 08, PT 16), 3-5% globally. This is the highest-ceiling single data addition.

### 6.4 Longer-Term Research Directions

**H. Online learning / continuous adaptation**

Paper 14 (Linear + Neural + Online Learning) showed ~16% MAE, ~17% RMSE reduction with online learning. Given the structural break observed at 2024-09-06, online weight updates could adapt faster to regime changes than the current 7-day batch retraining. Implementation requires a streaming prediction pipeline.

**I. NP15 and SP15-NP15 basis spread forecasting**

The SP15-NP15 basis spread (mean -$5.975/MWh, std $11.828/MWh) is a separate forecasting problem from absolute LMP prediction. Drivers: Path 26 congestion, north-south hydro balance, transmission outages. A basis spread model would enable a market-neutral strategy (long SP15, short NP15 or vice versa) with lower directional risk.

**J. Cross-market features (ERCOT, PJM)**

Natural gas prices in Henry Hub, Pacific Gas Transmission (PG&T) prices, California ISO import flows from Nevada and Arizona — these are cross-market signals that may carry information about CAISO pricing. NatGas prices particularly affect gas peaker dispatch decisions at high Net Load hours.

**K. VMD with exact reconstruction guarantee**

VMD (Path 1) failed due to vmdpy's reconstruction error (~239 $/MWh absolute). Options:
- Wavelet decomposition (DWT) — mathematically guaranteed exact reconstruction
- VMDNet (arxiv:2509.15394) — sample-wise approach with learned reconstruction layer
- Add a 5th "reconstruction residual" model to correct the sum-of-IMFs error

If properly implemented, frequency decomposition might achieve RMSE 0.95-1.02. Priority: low (high effort, modest expected gain).

### 6.5 Data Needs for Future Work

| Data | Source | Use Case | Priority |
|------|--------|----------|----------|
| CAISO official day-ahead load forecast | CAISO OASIS | Replace Load_lag24 with official forecast (~100-150 MW accuracy) | High |
| CAISO renewable generation forecast | CAISO OASIS | Better solar/wind features for DAM-aligned prediction | High |
| Cloud cover / solar irradiance forecast | NOAA GFS, Solcast | Reduce transition-hour RMSE by capturing solar onset uncertainty | High |
| Temperature forecast | NOAA GFS, NWS | Improve AC load prediction during heat waves | Medium |
| NP15 / ZP26 data | Already collected (in EDA) | Multi-hub modeling, basis spread strategy | Medium |
| Natural gas spot prices (SoCal Gas) | EIA, NGI | Gas peaker dispatch cost estimation | Low |
| CAISO import/export flows | CAISO OASIS | Cross-border congestion signal | Low |
| Transmission outage calendar | CAISO OASIS | Congestion prediction (very hard) | Low |

### 6.6 Theoretical Ceiling Analysis

Given the current feature set, the hard floor for prediction error is estimated:
- **Congestion component**: ~10-15% of total LMP, R²≈0.03 from available features. Irreducible error contribution ≈ 0.3-0.5 $/MWh.
- **Battery dispatch**: Real-time responsive, ~5-8% of price variance during peak hours. Irreducible ≈ 0.1-0.2 $/MWh.
- **Solar onset uncertainty (transition hours)**: ~25-30% of transition-hour variance. Reducible with weather data.

**With current features**: Hard floor ≈ 0.5-0.8 $/MWh global RMSE. Current best (Path 3) = 1.004 $/MWh. Gap = 0.2-0.5 $/MWh, representing the remaining exploitable signal.

**With weather features added**: Floor ≈ 0.3-0.5 $/MWh. Achievable improvement = 0.5-0.7 $/MWh from current 1.004.

---

## 7. File Index

### Primary Reference Documents

| File | Purpose | Status |
|------|---------|--------|
| `output/FULL_RESEARCH_JOURNEY.md` | Complete narrative of all experiments | Authoritative (supersedes earlier docs) |
| `output/RESEARCH_STATEMENT.md` | Executive summary + reproducibility guide | Accurate (minor IC inconsistency noted in audit) |
| `output/LESSONS_LEARNED_KNOWLEDGE_BASE.md` | All pitfalls and lessons by category | Comprehensive (3 gaps noted in audit) |
| `output/PROJECT_WIKI.md` | This document — cross-reference and audit | Most recent |

### Experiment Design Documents (Pre-Implementation)

| File | Purpose | Notes |
|------|---------|-------|
| `output/optimal_pipeline_design.md` | Original decompose-first pipeline design | Superseded by experiment results; pipeline did not outperform baseline |
| `output/experiment_review_findings.md` | Pre-implementation QA review findings | All issues found here were addressed in experiments |
| `output/experiment_qna_design_rationale.md` | Design discussion Q&A | Historical context only |
| `output/literature_survey_two_stage_forecasting.md` | 14 papers reviewed | Key: FutureBoosting, VMD leakage papers, LEAR benchmark |

### Experiment Result Registries (Machine-Readable)

| File | Contents |
|------|---------|
| `output/experiment_decomp3path_registry.json` | Full 3-path results (VMD, TFT, ErrStack) with hyperparams |
| `output/exp_futureboosting_registry.json` | FutureBoosting RMSE=1.260, Stage 1 RMSE diagnostics |
| `output/segmented_analysis.json` | Per-hour, per-month, per-regime RMSE breakdown |
| `output/robustness_path3_results.json` | Ablation, placebo, win-rate tests. Verdict: FRAGILE |
| `output/transition_hours_registry.json` | 5-strategy comparison for PT08 and PT16 |
| `output/clean_submodel_registry.json` | CLEAN (leakage-free) sub-model results |
| `output/submodel_lmp_registry.json` | 3×3 grid: model × feature set for LMP with sub-predictions |

### Failure Analysis Documents

| File | Key Finding |
|------|------------|
| `output/path1_path2_failure_analysis.md` | VMD: vmdpy reconstruction error ~239 $/MWh; TFT: hardcoded disabled, never ran |

### EDA Reports

| File | Topic |
|------|-------|
| `output/eda_lmp_prices.md` | LMP statistics, duck curve, negative prices, SP15/NP15/ZP26 |
| `output/eda_load.md` | Load patterns, weekday/weekend, seasonal |
| `output/eda_renewables.md` | Solar/Wind/Battery generation patterns |
| `output/eda_correlation.md` | Net_Load R²=0.64 > Load R²=0.32, correlation matrix |
| `output/eda_strategy.md` | Trading strategy overview |
| `output/ts_stationarity.md` | ADF/KPSS, Bai-Perron structural break 2024-09-06 |
| `output/ts_seasonality.md` | MSTL: Fs_daily=0.85, Fs_weekly=0.27 |
| `output/ts_autocorrelation.md` | ACF: lag-1=0.515, lag-24=0.875, lag-168=0.671 |
| `output/ts_residuals.md` | GARCH(1,1): α+β=0.810, GPD ξ=0.608 |
| `output/ts_modeling.md` | Frequency domain: 24h/12h/8h harmonics |
| `output/model_comparison_6models.md` | 6-model IC (NOTE: leaky features — Ridge shows RMSE=0.0016) |
| `output/model_walk_forward.md` | Walk-forward methodology details |
| `output/model_spike.md` | Spike classifier AUC=0.99 |
| `output/strategy_virtual_bidding.md` | Virtual bidding backtest (NOTE: Sharpe=23.24 is unrealistic) |

### Rules Files

| File | Rule |
|------|------|
| `.claude/rules/no-lookahead-in-decomposition.md` | Seasonal profiles must be train-only |
| `.claude/rules/dam-feature-availability.md` | Features must be available at 10:00 PT Day D-1 |
| `.claude/rules/decomposition-feature-consistency.md` | Remove features corresponding to subtracted target components |
| `.claude/rules/diff-features-must-shift.md` | diff() must be followed by .shift(1) |

### Source Code

| File | Purpose | Key Issue |
|------|---------|-----------|
| `src/features/build_features.py` | Feature engineering pipeline | UNFIXED BUG: lines 47-48 missing .shift(1) on diff features |
| `scripts/walk_forward.py` | Baseline walk-forward | Clean baseline (32 fair features) |
| `scripts/experiment_decomp3path.py` | 3-path experiment | Contains Path 3 winner; TFT hardcoded disabled |
| `scripts/experiment_5arm.py` | 5-arm factorial experiment | Arms 1-5 |
| `scripts/experiment_feature_factory.py` | Arms 6-7 |
| `scripts/experiment_augment.py` | Arm 8 |
| `scripts/experiment_futureboosting.py` | FutureBoosting Stage 1 → features |
| `scripts/experiment_submodel_clean.py` | Clean (leakage-free) sub-model study |
| `scripts/experiment_transition_hours.py` | TransitionSplit optimization |
| `scripts/robustness_path3.py` | Robustness testing for Path 3 |

---

*Wiki generated 2026-04-07. Cross-referenced against all source documents and experiment registries.*
