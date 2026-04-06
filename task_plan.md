# Task Plan: 5-Arm Factorial Experiment Execution

## Goal
Implement and validate the 2x2+1 factorial experiment comparing decompose-first vs end-to-end LMP forecasting.

## Phases

### Phase 1: Write experiment script [complete]
- **Owner**: coder agent
- **Output**: scripts/experiment_5arm.py (804 lines)
- **Status**: Done. Fourier seasonal, OLS fundamental, assert checks, DM test all included.

### Phase 2: Run experiment [complete]
- **Owner**: runner agent
- **Result**: Arm 1 WINS (RMSE=1.057). Decompose-first arms all worse.
- **Key**: Arm 3 (target-only) RMSE=3.350 — 3x worse, suspicious
- **Output**: results parquet, figures, markdown report
- **Expected runtime**: ~5-10 minutes (27 WF windows × 5 arms)

### Phase 3: Verify no critical issues [complete]
- **Owner**: verifier agent
- **Result**: 8/8 checks PASS, no bugs. Arm 3 degradation is structural (weak decomposition), not implementation error.
- **Checklist**:
  - [ ] C1: Seasonal profile uses train-only data (no look-ahead)
  - [ ] C2: All features available at DAM bid time (lag >= 24h)
  - [ ] H1: Arm 1 and Arm 3 have identical features
  - [ ] H2: Structural break handled
  - [ ] Factorial: Arms 2/3/4/5 correctly defined
  - [ ] Evaluation: LMP-space metrics, DM test, spike-separated RMSE

### Phase 4: Commit results [complete]
- **Owner**: lead
- **Commit**: 89eb80d

## Decisions Log
| Decision | Rationale |
|----------|-----------|
| 2x2 factorial instead of 3-arm ablation | Clean causal attribution (Q&A doc) |
| Fourier basis for seasonal instead of median | Avoids look-ahead bias (Review C1) |
| OLS for fundamental instead of tree model | Stage 1 should be intentionally weak (Q&A Q2) |
| Lead agent does NOT write code | Separation of concerns, cleaner execution |

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
| (none yet) | | |
