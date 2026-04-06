# CAISO 电价预测最优Pipeline设计文档

> 核心理念：**先分解，再建模。确定性的东西直接算，ML只学非平凡的部分。**

---

## 一、设计哲学

传统做法是把所有特征扔进一个end-to-end模型让它自己学。
我们的做法不同——**先把价格拆成几个可解释的组件，已知的部分直接计算出来，让ML模型专注学习真正不确定的残差。**

这样做的好处：
1. ML不需要浪费容量去学"白天比晚上便宜"这种trivial的规律
2. ML不需要去学"负荷高→价格高"这种已知的物理关系
3. 模型只聚焦在：**给定基本面预期，实际偏差会是多少？**
4. 可解释性强——每一层的贡献清晰可量化

---

## 二、价格分解公式

```
LMP(t) = Seasonal(t) + FundamentalResponse(t) + Residual(t) + SpikeOverlay(t)
         ├──────────┘   ├───────────────────┘   ├──────────┘   ├──────────────┘
         确定性           半确定性                ML学习目标      独立二分类模型
         直接计算          已知关系回归            LightGBM        概率调整
```

### 组件详解

| 组件 | 含义 | 怎么算 | 研究依据 |
|------|------|--------|---------|
| **Seasonal(t)** | 日内周期+周周期+月度基线 | MSTL分解提取的seasonal profile | Fs_daily=0.85 (强), Fs_weekly=0.27, 月均价差$27.5 |
| **FundamentalResponse(t)** | 净负荷-价格响应曲线 | Net_Load_lag1 × 回归系数 | Net_Load→LMP R²=0.64, 斜率0.0021$/MW |
| **Residual(t)** | 扣除以上后的不可解释偏差 | LMP - Seasonal - FundamentalResponse | **这才是ML的学习目标** |
| **SpikeOverlay(t)** | 极端事件概率调整 | LightGBM Classifier, P(spike) | AUC=0.99, Poisson到达率λ=0.2/月 |

---

## 三、Pipeline架构（6个Stage）

```
Stage 0: Data & Feature Assembly
    │
    ▼
Stage 1: Deterministic Baseline（确定性基线）
    │  ── Seasonal Profile: MSTL提取的24h+168h模式
    │  ── 不需要ML，直接查表/计算
    │
    ▼
Stage 2: Fundamental Response（基本面响应）
    │  ── Net_Load → LMP 回归关系 (R²=0.64)
    │  ── Solar压价效应 (-$1.9/MWh per 1000MW)
    │  ── 用IS数据拟合回归系数，OOS直接应用
    │
    ▼
Stage 3: Residual ML Model（残差预测 ← ML的主战场）
    │  ── 目标: y = LMP - Seasonal - FundamentalResponse
    │  ── 输入: lag residuals + volatility features + regime indicators
    │  ── 模型: Per-regime LightGBM ensemble
    │  ── Walk-forward: 每7天retrain
    │
    ▼
Stage 4: Spike Probability（极端事件检测）
    │  ── 正spike (>$105) 和 负spike (<-$20) 分别检测
    │  ── 用于风控层的仓位调整，不修改点预测
    │
    ▼
Stage 5: Ensemble & Risk（合成 + 风控）
    │  ── Final = Seasonal + Fundamental + ML_Residual
    │  ── 置信区间: ± EWMA_vol × z
    │  ── 仓位: f(signal_strength, spike_prob, volatility, regime)
    │
    ▼
Stage 6: Virtual Bidding Backtest（策略回测）
       ── INC/DEC交易 + 日止损 + 绩效评估
```

---

## 四、各Stage详细设计

### Stage 1: Deterministic Baseline — "不需要学的部分"

#### 1a. 日内季节性 (Fs=0.85, 非常强)

从IS数据（2024-04 ~ 2025-09）提取每小时的中位数价格profile:

```
seasonal_hourly[h] = median(LMP at hour h, over IS period)
```

- PT 13:00 ≈ $9/MWh（太阳能高峰谷底）
- PT 19:00 ≈ $55/MWh（鸭子曲线峰值）
- 日内价差 ≈ $46/MWh — 这个模式极其稳定

#### 1b. 工作日/周末效应

研究发现工作日比周末平均贵$2.31/MWh（负荷差2.31GW）:

```
weekday_adj = +$1.16 if is_weekday else -$1.16
```

#### 1c. 月度基线

月均价差从$13.7（April）到$41.2（July），差距$27.5:

```
monthly_baseline[m] = median(LMP in month m, over IS period) - overall_median
```

#### 组合

```python
deterministic_baseline(t) = seasonal_hourly[hour(t)]
                           + weekday_adj(t)
                           + monthly_baseline[month(t)]
```

**关键点**: 这部分完全从IS历史数据统计得出，不需要任何ML。它是一个lookup table。

---

### Stage 2: Fundamental Response — "已知关系的部分"

研究已经建立了明确的因果关系（Granger因果检验 p<0.001）:

#### 2a. 净负荷→价格响应

```python
# IS数据拟合 (OLS)
LMP_deseasonalized = LMP - deterministic_baseline
fundamental_model: LMP_deseason ~ β₁·Net_Load_lag1 + β₂·Solar_lag1 + β₃·Load_lag1

# 研究数据:
# Net_Load → LMP: R²=0.64, slope=0.0021 $/MWh per MW
# Solar → LMP: slope=-0.0019 $/MWh per 1000MW
# Load leads LMP by 1h (CCF peak at lag+1=0.570)
```

#### 2b. 为什么用回归而不是让ML学？

因为这个关系是**物理驱动的确定性关系**:
- 电力调度的边际定价机制决定了：净负荷↑ → 启用更贵的边际机组 → LMP↑
- 这个关系在任何电力市场都成立，不会过拟合
- ML模型如果要自己学这个关系，需要消耗大量模型容量在一个已知answer上

#### 2c. 输出

```python
fundamental_response(t) = β₁·Net_Load_lag1(t) + β₂·Solar_lag1(t) + β₃·Load_lag1(t)
```

**注意**: 全部用lag值（t-1），无任何当期泄露。

---

### Stage 3: Residual ML Model — "ML的主战场"

#### 3a. 目标变量

```python
residual(t) = LMP(t) - deterministic_baseline(t) - fundamental_response(t)
```

这个residual包含了所有**非平凡的、无法从季节性和基本面直接推导的信息**:
- 市场情绪和交易行为
- 阻塞突发事件（Congestion R²=0.03，几乎无法从负荷预测）
- 天气异常冲击
- 电网设备故障
- 跨时段的动量/均值回归效应

#### 3b. 输入特征 — 为residual量身定制

**Residual自身的lag特征（最重要）:**
- residual_lag1, residual_lag2, residual_lag24, residual_lag168
- residual_roll24_mean, residual_roll24_std
- residual_diff1

**LMP分量特征:**
- Congestion_lag1（阻塞难预测，让ML学）
- Loss_lag1
- Energy_lag1

**波动率特征:**
- LMP_roll24_std, LMP_zscore
- residual_roll24_std（残差自身的波动率）

**Regime指示器:**
- regime_solar_peak, regime_evening_ramp, regime_night, regime_morning
- 这些是one-hot编码，告诉模型当前处于哪个市场状态

**交互特征:**
- hour × residual_lag1（不同小时的残差持续性不同）

#### 3c. 分Regime建模

研究发现不同波段的价格驱动因子完全不同:

| Regime | PT Hours | 价格特征 | ML重点学什么 |
|--------|----------|---------|-------------|
| Solar Peak | 10-15 | 低价/负价，太阳能主导 | 负价深度、Battery调度偏差 |
| Evening Ramp | 16-20 | 高波动，spike高发 | 爬坡速度异常、天然气机组启停 |
| Night Stable | 21-06 | 相对平稳，基荷 | 微小的基荷偏差 |
| Morning Trans | 07-09 | 转换期 | 太阳能启动时机偏差 |

训练4个regime-specific LightGBM + 1个global LightGBM:

```python
final_residual_pred(t) = 0.6 × regime_model[regime(t)].predict(t)
                        + 0.4 × global_model.predict(t)
```

#### 3d. Walk-Forward

- 每7天retrain（与现有pipeline一致）
- OOS: 2025-10-01 ~ 2026-04-05
- 5个模型同时retrain

---

### Stage 4: Spike Model — "独立的极端事件检测器"

已有模型（AUC=0.99），保持不变。

**与pipeline的接口:**
- 输出 P(spike_positive) 和 P(spike_negative)
- 不修改Stage 3的点预测
- 只影响Stage 5的仓位管理和置信区间

**Spike特征（研究发现）:**
- Spike集中在PT 09:00-14:00 (UTC 17:00-22:00) — 鸭子曲线傍晚爬坡
- 夏季(Jul-Sep)和冬季(Dec-Jan)是高发期
- LMP_lag1是spike最强预测特征
- Poisson到达率 λ=0.2/月

---

### Stage 5: Ensemble & Risk — "合成+风控"

#### 5a. 最终预测合成

```python
LMP_pred(t) = deterministic_baseline(t)      # Stage 1
            + fundamental_response(t)          # Stage 2
            + residual_pred(t)                 # Stage 3

confidence_interval = LMP_pred ± z × ewma_vol(t)  # 动态CI
```

#### 5b. 交易信号

```python
signal(t) = (LMP_pred(t) - LMP(t-1)) / ewma_vol(t)

if signal > +threshold → INC (卖DAM, 预期DAM>RTM)
if signal < -threshold → DEC (买DAM, 预期RTM>DAM)
```

#### 5c. 风控仓位计算

```python
raw_position = clip(|signal|, 0, MAX_MW)

# 1. Spike降仓
spike_adj = 1.0 if P(spike) < 0.3 else max(0, 1 - P(spike))

# 2. 波动率反比（高波动缩仓）
vol_adj = baseline_vol / current_ewma_vol

# 3. Regime仓位上限
regime_cap = {
    "solar_peak": 4,    # MW, 相对安全
    "evening_ramp": 2,  # MW, spike高发，保守
    "night": 5,         # MW, 最稳定
    "morning": 3,       # MW, 转换期
}

# 4. 日止损
if daily_cumulative_pnl < -$2000: position = 0

final_position = min(raw_position × spike_adj × vol_adj, regime_cap[regime(t)])
```

---

### Stage 6: Backtest & Evaluation

#### 评估维度

| 维度 | 指标 | 基线（现有单模型） | 目标 |
|------|------|----------------|------|
| **预测精度** | RMSE | 1.06 | ≤ 1.00 |
| | Direction% | 87.8% | ≥ 88% |
| | 分regime RMSE | 未分 | 各regime单独评估 |
| **策略表现** | Sharpe | 23.24 (存疑) | 2.0-5.0 (合理) |
| | Win Rate | 100% (不合理) | 55-65% |
| | Max Drawdown | $0 (不合理) | 允许<$5,000 |
| **风控有效性** | 止损触发次数 | 0 | 期望>0（说明风控在工作） |
| | Spike回避率 | 未评估 | >80% |

#### 分解贡献度分析（关键输出）

```
各Stage对最终RMSE的贡献:
  Stage 1 (Seasonal) alone:      RMSE = ?  (纯季节性预测的误差)
  + Stage 2 (Fundamental):       RMSE = ?  (加上基本面后的误差)
  + Stage 3 (ML Residual):       RMSE = ?  (加上ML后的误差 ← 最终)

各Stage的增量改善:
  Seasonal baseline:             解释 ~60% 的价格变异
  + Fundamental response:        额外解释 ~25%
  + ML residual:                 额外解释 ~10-15%
```

这个分解让我们精确知道每一层的价值——如果ML层只贡献了2%的改善，那说明市场效率高，非平凡信号很弱，这本身就是一个重要的研究结论。

---

## 五、为什么这个架构优于单一end-to-end模型？

| 维度 | 单一LightGBM | 分解Pipeline |
|------|-------------|-------------|
| **可解释性** | 黑箱，feature importance是间接的 | 每层贡献可量化 |
| **数据效率** | 需要大量数据去学seasonal pattern | Seasonal直接从统计得出 |
| **泛化能力** | 如果seasonal pattern shift，整个模型失效 | 只需更新Stage 1的lookup table |
| **过拟合风险** | ML可能"学到"seasonal而非真正的alpha | ML只看residual，信噪比更高 |
| **面试展示** | "我用了LightGBM" | "我先分解价格结构，然后..." |
| **风控集成** | 后处理 | 原生嵌入pipeline |

---

## 六、文件结构

```
scripts/
├── optimal_pipeline.py          # Master orchestrator (单文件，完整pipeline)
output/
├── optimal_pipeline_design.md   # 本文档
├── optimal_pipeline_results.md  # 运行结果报告
├── figures/
│   ├── pipeline_decomposition.png    # 价格分解可视化
│   ├── pipeline_residual_dist.png    # 残差分布
│   ├── pipeline_regime_rmse.png      # 分regime精度
│   ├── pipeline_pnl_overview.png     # 策略PnL
│   └── pipeline_contribution.png     # 各层贡献度
```

---

## 七、面试话术

> "我的pipeline不是简单地把特征扔进模型——我先将电价分解为三个可解释的组件：
> 第一是日内季节性（Fs=0.85的强周期），这是确定性的，直接从历史统计算出来，不需要ML；
> 第二是基本面响应（净负荷→价格，R²=0.64），这是已知的物理关系，用简单回归就够了；
> 第三才是残差——扣除前两层后的不可解释部分，这才是ML的学习目标。
>
> 这样做的好处是ML模型不需要浪费容量去学trivial的规律，可以专注在真正的alpha信号上。
> 同时每一层的贡献可以精确量化——如果ML层只改善了2%，那说明市场很有效，这本身就是结论。
>
> 风控方面，我用了一个AUC=0.99的spike分类器做实时预警，加上波动率反比仓位和分regime风控上限，
> 确保在鸭子曲线傍晚爬坡等高风险时段自动降仓。"
