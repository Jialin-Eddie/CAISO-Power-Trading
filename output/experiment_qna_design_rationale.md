# Experiment Design Q&A: 为什么这样设计，而不是那样？

> 记录于 2026-04-07，在实验实施前对设计决策的深入讨论。

---

## Q1: 如果不同arm用不同features，比较的到底是features还是方法论？

### 问题

Reviewer建议Arm 2/3应移除已减去组件对应的features。但这样target和features同时变了，无法归因：改善来自target分解还是feature变化？

### 回答

这个质疑完全成立。原始3-arm设计存在混淆。

**解决方案：2×2 factorial design**

```
                     │ 原始features │ + deterministic预测值作为新feature │
─────────────────────┼──────────────┼──────────────────────────────────┤
 Target = LMP        │  Arm 1 (基线) │  Arm 2 (只加features)            │
─────────────────────┼──────────────┼──────────────────────────────────┤
 Target = Residual   │  Arm 3 (只改target)│  Arm 4 (target+features都改) │
```

- Arm 1 vs Arm 2: 纯feature效果（target不变）
- Arm 1 vs Arm 3: 纯target效果（features不变）
- Arm 1 vs Arm 4: 完整pipeline效果
- 交互效应: Arm 4 > Arm 2 + Arm 3 之和？→ 协同效应

这是唯一能干净归因的设计。

---

## Q2: 捕捉deterministic组件为什么用Fourier/OLS？能不能用树模型或TCN？

### 问题

Fourier sin/cos只是近似，OLS只能拟合线性关系。为什么不用LightGBM或TCN来更精确地捕捉seasonal pattern和fundamental response？

### 回答

**可以用，但Stage 1应该"故意弱一点"。**

原因：显式两阶段分解（Stage 1学seasonal → Stage 2学残差）本质上就是gradient boosting自己在做的事。LightGBM的每一轮iteration就是拟合前一轮的残差。

**显式分解的价值在于domain knowledge引导**——你告诉模型"先学这个pattern"，而不是让它自己摸索。但如果Stage 1太强：

1. **Stage-to-stage leakage**: Stage 1过拟合训练数据，不仅学了seasonal还"偷学"了部分residual → Stage 2看到的残差比真实的小 → Stage 2低估预测难度
2. **分工模糊**: 如果Stage 1是一个深LightGBM，那Stage 1 + Stage 2就只是两个serial boosting模型 → 不如单一更深的模型
3. **可解释性丧失**: 简单模型（Fourier/OLS）的贡献可精确量化，复杂模型的Stage 1贡献是黑箱

**类比因子投资中性化**: 你用简单的线性回归去中性化market/size/value因子，而不是用非线性模型。因为如果中性化模型太强，可能把alpha也中性化掉了。

**结论**: 增加Arm 5（Stage 1用小LightGBM替代OLS）来实验验证，但预期：
- 如果Stage 1太弱（Fourier）→ 残差含确定性残留 → Stage 2需要额外学习
- 如果Stage 1太强（深LightGBM）→ stage leakage → 可能不如单一模型
- 最优Stage 1应该在"弱到中"之间

---

## Q3: FFT谐波为什么不直接用模型捕捉？

### 问题

12h和8h的FFT harmonic可以被LightGBM通过hour feature的splits学到，为什么要单独作为sin/cos features？

### 回答

两个不同的用途：

- **作为feature**: sin/cos(hour/12)喂给模型 → 模型用它来预测LMP → 标准feature engineering
- **从target中减去**: 用sin/cos计算baseline → LMP - baseline = 残差 → 改变学习目标

前者不改变"模型要预测什么"，后者改变了。我们的实验核心就是对比这两种方式的效果。

在实验中，12h/8h harmonics同时作为feature（所有arm）AND 作为Tier 1 baseline的一部分（Arm 3/4）。Arm 1/2看到这些features但target是raw LMP；Arm 3/4看到同样的features但target是residual。这样就能分离出"作为feature"和"从target减去"的不同贡献。

---

## Q4: Fundamental Response用OLS太粗糙，非线性模型更好？

### 问题

Net_Load→LMP的关系是非线性的（高负荷段supply curve更陡），OLS只能拟合线性。为什么不用更好的模型？

### 回答

**同意OLS太粗糙，但解决方案不是上复杂模型，而是上"恰好够用"的模型。**

Supply curve的非线性是已知的物理结构：
- 低净负荷：只有便宜的基荷在运行 → β_low ≈ 0.001
- 中净负荷：中间机组启动 → β_mid ≈ 0.002
- 高净负荷：贵的peaker机组顶上 → β_high ≈ 0.005

用**分段线性回归**（2-3个breakpoint）就足够捕捉这个形状。不需要树模型/神经网络——因为：
1. 物理关系就是分段线性的（阶梯式供给曲线）
2. 分段线性模型的参数可以直接解释为"各负荷段的边际成本斜率"
3. 过拟合风险极低（只有6-9个参数）

Arm 5中Stage 1用小LightGBM，会隐式地学到这种分段关系。但分段线性更透明、更安全。

---

## 设计原则总结

1. **实验应分离因果**: 2×2 factorial比多arm ablation更clean
2. **Stage 1应故意弱**: 用domain knowledge引导，但不过拟合
3. **复杂度应匹配确定性程度**: 越确定的component用越简单的模型
4. **所有设计决策都应有实验验证**: 不要凭直觉选——跑数据看
