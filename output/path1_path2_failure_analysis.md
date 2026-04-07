# Path 1 & Path 2 Failure Analysis

> Date: 2026-04-07 | Investigator: Independent QA agent

---

## Path 1 (VMD): RMSE=45.96 — Architectural Failure

### Root Cause

**vmdpy's VMD with tau=0 does NOT guarantee sum(IMFs) = original signal.**

VMD is a variational optimization algorithm that minimizes bandwidth subject to a reconstruction penalty. With tau=0, the reconstruction constraint is effectively relaxed. This is fundamentally different from EMD (which does reconstruct exactly).

The code's original design assumed `abs(sum(imfs) - LMP).max() < 1e-6` — this is mathematically unachievable with vmdpy's formulation. The assertion was silently weakened to a soft warning, allowing reconstruction errors of any magnitude to propagate through 4 independent per-IMF models.

### Failure Chain

```
VMD(tau=0) → imperfect reconstruction (error ~239 absolute)
    → 4 independent LightGBM models each predict their IMF
    → sum(predictions) ≠ LMP (no reconstruction guarantee)
    → predictions structurally decoupled from LMP scale
    → RMSE = 45.96 (garbage)
```

### Secondary Issues

| Issue | Impact |
|-------|--------|
| Odd-length input trimming (vmdpy drops 1 sample) | lag1 boundary error, ~3% of RMSE |
| Soft warning instead of hard assert | Allowed bad decompositions to proceed |
| Per-window VMD changes IMF basis every 7 days | No cross-window consistency |

### Is It Fixable?

Yes, but requires a different approach (not parameter tuning):
- **Option A**: Add 5th "reconstruction residual" model: `residual = LMP - sum(IMFs)`
- **Option B**: Switch to exact-reconstruction decomposition (DWT wavelets, EEMD)
- **Option C**: VMDNet sample-wise approach with learned reconstruction layer

Effort: High. Expected RMSE after fix: 0.95-1.02. Priority: Low.

### Literature Context

80%+ of VMD electricity forecasting papers silently decompose train+test together (look-ahead bias). Our train-only approach is methodologically correct but exposes the reconstruction problem that other papers hide by using future data.

---

## Path 2 (TFT): Never Ran — Implementation Decision

### Root Cause

**TFT was hardcoded-disabled by the coder agent before execution.**

```python
# Line 116-118 of experiment_decomp3path.py:
# TFT training takes ~2min/window × 27 windows = ~57min total.
# Disabled for walk-forward experiment due to time constraints.
TFT_AVAILABLE = False
```

TFT was never attempted. GPU was detected, pytorch-forecasting imported successfully, but the developer preemptively disabled it.

### Additional Issues Found

| Issue | Impact |
|-------|--------|
| precision changed from "16-mixed" to "32-true" | 1.5-2x slower than planned |
| num_workers=0 on Windows | DataLoader is CPU bottleneck, not GPU |
| 127s/window estimate was for FP32 + single-threaded DataLoader | Overestimated by ~2x |
| 27 retrain-from-scratch cycles | Worst case for transformers (no warm-start) |

### Is It Fixable?

Yes, medium effort. Five levers:

1. **Restore 16-mixed precision** (RTX 4070 Tensor Cores)
2. **Warm-start**: Initialize from previous window's weights instead of scratch
3. **Reduce hidden_size**: 64 → 16 (this is a small dataset)
4. **Reduce max_epochs**: 20 → 1 (with warm-start, 1 epoch suffices)
5. **Re-enable TFT_AVAILABLE = True**

Estimated time after fixes: 10-25s/window → 5-11 min total (acceptable).

### Is TFT Even Appropriate?

Questionable. This problem has:
- Strong autoregressive structure (IC=0.9987 from LightGBM)
- Single time series with ~17K rows (marginal for transformers)
- 27 retrain cycles (transformers prefer long stationary training)

TFT's edge is on multi-horizon, multi-series forecasting with many covariates. For single-series hourly price with dominant lag-24 signal, it likely matches but doesn't beat the LightGBM baseline.

Expected RMSE: 1.00-1.10. Unlikely to beat Path 3 (1.004).

### Recommendation

Worth one run for completeness. Budget: one afternoon.

---

## Priority Matrix

| Path | Status | Fixable? | Effort | Expected RMSE | Action |
|------|--------|----------|--------|---------------|--------|
| Path 3 (ErrStack) | RMSE=1.004 | Already works | — | 1.004 | Keep as winner |
| Path 2 (TFT) | Never ran | Yes | Medium | 1.00-1.10 | Run once for comparison |
| Path 1 (VMD) | Broken | Yes, new architecture | High | 0.95-1.02 | Accept negative result |

---

## Sources

- [VMDNet: Temporal Leakage-Free VMD](https://arxiv.org/html/2509.15394v2)
- [Information leakage in time series via EMD — Scientific Reports](https://www.nature.com/articles/s41598-024-80018-9)
- [vmdpy GitHub (vrcarva/vmdpy)](https://github.com/vrcarva/vmdpy)
- [pytorch-forecasting Memory Issue #1322](https://github.com/sktime/pytorch-forecasting/issues/1322)
