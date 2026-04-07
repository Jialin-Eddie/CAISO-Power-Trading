# QuantStrategy — CAISO Electricity Price Forecasting

## Project Context
- CAISO SP15/NP15 DAM LMP hourly data (2024-04 ~ 2026-04)
- Interview project for electricity trader position
- Python + LightGBM + Walk-Forward validation

## Environment
- Python: system Python on Windows
- Key deps: lightgbm, pandas, numpy, scipy, scikit-learn, matplotlib
- Data: `data/raw/` (parquet, gitignored), regenerate via `src/download/fetch_*.py`

## Critical Rules (from experiment review 2026-04-07)

@.claude/rules/no-lookahead-in-decomposition.md
@.claude/rules/dam-feature-availability.md
@.claude/rules/decomposition-feature-consistency.md
@.claude/rules/diff-features-must-shift.md

## Known Bugs (must fix before any new experiment)
- `features.parquet` has unshifted LMP_diff1/diff24 — contains current LMP(t). Must rebuild with `.shift(1)` before running clean experiments. All 16 prior arms affected equally (relative ranking valid, absolute RMSE optimistic).

## Key Research Findings (affect all modeling decisions)
- Net_Load is #1 predictor (R²=0.64), not gross Load (R²=0.32)
- LightGBM dominates all deep learning models on this task
- Structural break at 2024-09-06 (battery >10GW) — fit models on post-break data when possible
- Price distribution has extreme fat tails (kurtosis=400, GPD ξ=0.608)
- DAM bid deadline is 10:00 PT Day D-1 — all features must be available by then

## Pipeline Architecture
- See `output/optimal_pipeline_design.md` for the decompose-first forecasting design
- See `output/experiment_review_findings.md` for QA review of experiment design
