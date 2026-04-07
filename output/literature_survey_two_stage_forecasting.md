# Literature Survey: Two-Stage Electricity Price Forecasting

> Date: 2026-04-07 | 14 papers reviewed across 5 search dimensions

---

## Most Relevant Papers

### Paper 8: FutureBoosting (2026) — Stage 1 predicts future variables as features
- **Title:** Regression Models Meet Foundation Models: A Hybrid-AI Approach to Practical Electricity Price Forecasting
- **Authors:** Yunzhong Qiu et al.
- **URL:** https://arxiv.org/abs/2603.06726
- Stage 1: Frozen TSFM generates forecasts of unavailable future variables (load, renewables)
- Stage 2: TSFM predictions injected as enriched features into XGBoost/RF
- **Key:** NOT subtracted from target, used AS FEATURES. MAE reduction >30%
- Ablation proves improvement is NOT ensemble averaging — TSFM provides information regression cannot access

### Paper 12: Lago/Weron Benchmark (2021) — Simple averaging is hard to beat
- **Title:** Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms, best practices and an open-access benchmark
- **URL:** https://www.sciencedirect.com/science/article/pii/S0306261921004529
- LEAR (LASSO autoregressive) matches most deep learning approaches
- Simple equal-weight averaging reliably outperforms individual models
- **Warning:** many "error correction" claims vanish under rigorous benchmarking

### Paper 13: Ensemble Residual Learning (2023) — Tests error correction vs ensemble
- **Title:** A hybrid system based on ensemble learning to model residuals for time series forecasting
- **URL:** https://www.sciencedirect.com/science/article/abs/pii/S0020025523011994
- Phase 1: Linear model → Phase 2: ML learns residuals → Phase 3: sum
- **Includes ablation:** residual correction > simple averaging, but margin depends on nonlinearity of residual process
- For highly nonlinear series the gap is larger

### Paper 10: Information Leakage in EMD/VMD (2024) — Negative result
- **Title:** Research on information leakage in time series prediction based on empirical mode decomposition
- **URL:** https://www.nature.com/articles/s41598-024-80018-9
- 80%+ of published VMD/EMD papers have look-ahead bias (decompose train+test together)
- Leakage-corrected accuracy is substantially lower than reported
- Confirms our VMD negative result is expected when done correctly

### Paper 11: VMDNet (2025) — Leakage-free VMD architecture
- **Title:** VMDNet: Temporal Leakage-Free Variational Mode Decomposition for Electricity Demand Forecasting
- **URL:** https://arxiv.org/abs/2509.15394
- Sample-wise VMD: each forecast window decomposed independently
- Best in 8/9 experimental settings
- Prior VMD papers consistently suffer from temporal leakage AND bad hyperparameter tuning

---

## Other Relevant Papers

### Paper 1: LTSC Extrapolation (2025)
- **Title:** Extrapolating the long-term seasonal component of electricity prices for forecasting in the day-ahead market
- **URL:** https://arxiv.org/abs/2503.02518
- Decompose into LTSC + residual, predict each separately, recombine
- 3-15% RMSE improvement on German/Spanish markets over 5 years
- Proper LTSC extrapolation matters more than residual model choice

### Paper 3: LSTM Forecasts as XGBoost Features (2023)
- **Title:** An Error Correction Mid-term Electricity Load Forecasting Model Based on Seasonal Decomposition
- **URL:** https://arxiv.org/abs/2306.10826
- LSTM predictions used as INPUT FEATURES to XGBoost (not subtracted)
- Stage 2 learns whether and how much to trust Stage 1

### Paper 5: Decomposition + Error Correction (2021)
- **Title:** Multi-step-ahead electricity load forecasting using a novel hybrid architecture with decomposition-based error correction strategy
- **URL:** https://www.sciencedirect.com/science/article/abs/pii/S0960077921008079
- CEEMDAN + LSTM Stage 1 → Error correction Stage 2
- Stage 2 predicts actual residual from Stage 1 (not independent forecast)
- 0.274-0.405% MAPE improvement

### Paper 6: TCN-GRU + Real-time Decomposition (2024)
- **Title:** Two-stage forecasting of TCN-GRU short-term load considering error compensation and real-time decomposition
- **URL:** https://link.springer.com/article/10.1007/s12145-024-01456-7
- Real-time decomposition (avoids information leakage)
- Adaptive VMD on Stage 1 errors for error compensation

### Paper 7: XGBoost + Error Correction Features (2025)
- **Title:** Strategic enhancements in electricity price forecasting: The role of XGBoost and error correction features
- **URL:** https://www.sciencedirect.com/science/article/pii/S2590123025016792
- Lagged forecast errors from ARIMA included as XGBoost input features
- sMAPE 1.77-11.41% across ISO New England

### Paper 9: Fundamental + Stochastic Hybrid (2023)
- **Title:** A hybrid model for day-ahead electricity price forecasting: Combining fundamental and stochastic modelling
- **URL:** https://arxiv.org/abs/2304.09336
- Stage 1: Techno-economic merit order model
- Stage 2: Statistical models incorporate market behavior
- Fundamental forecast NOT subtracted — both signals combined

### Paper 14: Linear + Neural + Online Learning (2026)
- **Title:** Electricity Price Forecasting: Bridging Linear Models, Neural Networks and Online Learning
- **URL:** https://arxiv.org/abs/2601.02856
- Online learning as continuous error correction
- ~16% MAE, ~17% RMSE reduction vs benchmarks

---

## Key Takeaways for Our Research

1. **"Feature injection" > "residual subtraction"** — Papers 3, 8, 9 all use Stage 1 output as features, not subtracted from target
2. **Simple averaging is a very strong baseline** — Paper 12 warns that many "error correction" claims are just ensemble effects
3. **VMD/EMD leakage is widespread** — Papers 10, 11 confirm 80%+ of literature has this bug; our train-only VMD is correct
4. **FutureBoosting paradigm** — Stage 1 should predict UNAVAILABLE future variables, not decompose known patterns. This provides genuinely new information that Stage 2 cannot derive from lags alone
