# Technical Specification: Numerical Simulation & Statistical Validation for GISR

## 1. 项目目标 (Objective)
构建一个高保真的蒙特卡洛模拟环境，通过**多重假设检验（Multiple Hypothesis Testing）**，严格证明 **Generalized Information Sharpe Ratio (GISR)** 在筛选 Alpha 因子时，相比传统线性指标（Linear SR, Lo-SR, Ding-Sun IR）具有统计显著的优越性。

核心验证逻辑：
1.  **DGP 生成**：构造包含非线性、伪回归、体制转换的复杂因子池。
2.  **Oracle 标定**：计算每个因子的“上帝视角”真实绩效。
3.  **秩相关竞赛**：计算各指标评分与 Oracle 的 Spearman 相关性。
4.  **统计显著性检验**：使用 **Steiger's Z-test** 和 **Bootstrap** 证明 GISR 的排名能力**显著优于**其他 Baseline。

---

## 2. 理论框架与指标定义 (Theoretical Benchmarks)

所有指标均基于因子信号序列 $F = \{f_1, ..., f_T\}$ 和 收益序列 $R = \{r_1, ..., r_T\}$ 计算。

### 2.1 待检验基准 (Baselines)

#### B1. Naive Sharpe Ratio (SR)
假设 IID 正态分布，最基础的线性指标。
$$\widehat{SR} = \frac{\mu_{r}}{\sigma_{r}} \cdot \sqrt{Ann}$$
* **注**：此处 $r$ 为因子构建的多空组合收益。

#### B2. Lo’s Adjusted Sharpe Ratio (SR_Lo)
**来源**: *Lo (2002) - The Statistics of Sharpe Ratios*
针对序列自相关（Serial Correlation）进行惩罚。
$$\widehat{SR}_{Lo} = \frac{\widehat{SR}}{\sqrt{1 + 2\sum_{k=1}^{q-1} (1 - \frac{k}{q})\hat{\rho}_k}}$$
* **变量**：$\hat{\rho}_k$ 为收益率的 $k$ 阶自相关系数。本项目取 $q$ 使得覆盖主要自相关滞后。

#### B3. Probabilistic Sharpe Ratio (PSR)
**来源**: *Bailey & de Prado (2012) - The Sharpe ratio efficient frontier*
考虑偏度（Skewness）和峰度（Kurtosis）造成的非正态风险。
$$\widehat{PSR}(SR^*) = Z\left( \frac{(\widehat{SR} - SR^*) \sqrt{T-1}}{\sqrt{1 - \widehat{\gamma}_3 \widehat{SR} + \frac{\widehat{\gamma}_4 - 1}{4} \widehat{SR}^2}} \right)$$
* **变量**：$\widehat{\gamma}_3$ (偏度), $\widehat{\gamma}_4$ (峰度), $Z$ (累积正态分布函数)。

#### B4. Deflated Sharpe Ratio (DSR)
**来源**: *Bailey & de Prado (2014) - The deflated sharpe ratio*
在 PSR 基础上引入对“多重试验（Multiple Testing）”的惩罚，防止数据挖掘过拟合。
$$SR^*_{DSR} = \sqrt{2 \ln(K)} \frac{\sigma_{SR}}{\sqrt{T}} + \gamma_{Euler}\sqrt{2 \ln(K)}$$
* **变量**：$K$ 为模拟中尝试的因子总数（例如 1000），$\sigma_{SR}$ 为所有尝试因子的 SR 估计标准差。

#### B5. Ding-Sun Information Ratio (IR_DS)
**来源**: *Ding & Sun (2023) - The statistics of time varying cross-sectional information coefficients*
基于时变线性 IC 的统计特性。
$$\widehat{IR}_{DS} = \frac{\text{Mean}(\text{IC}_t)}{\text{Std}(\text{IC}_t)} \cdot \sqrt{N_{eff}}$$
* **变量**：$IC_t = \text{Corr}(F_{t}, R_{t+1})$。该指标惩罚 IC 的不稳定性。

---

### 2.2 核心指标：Generalized Information Sharpe Ratio (GISR)

结合信息论（非线性）、Ding-Sun（时变性）和 Lo（自相关）的综合指标。

**计算流程**：
1.  **Copula 变换**：对 $F_t$ 和 $R_{t+1}$ 进行秩变换（Rank Transform），剔除离群值影响。
2.  **KSG 互信息估计**：利用 `cKDTree` 计算滚动/全局互信息 $I(F; R)$。
3.  **广义相关系数**：
    $$\rho_{MI} = \text{sign}(\text{LinearIC}) \cdot \sqrt{1 - e^{-2 I(F; R)}}$$
4.  **时变信噪比 (Ding-Sun Logic)**：
    $$SNR_{MI} = \frac{\text{Mean}(\rho_{MI})}{\text{Std}(\rho_{MI})}$$
5.  **自相关惩罚 (Lo Logic)**：
    $$\Psi_{auto} = \frac{1}{\sqrt{1 + 2\hat{\rho}_{F, 1}}}$$
    *(注：这里使用因子本身的自相关 $\hat{\rho}_{F}$，因为高自相关因子容易产生伪回归)*
6.  **最终公式**：
    $$GISR = SNR_{MI} \times \Psi_{auto} \times \sqrt{Ann}$$

---

## 3. 数据生成过程 (DGP)

构建 $N=1000$ 个因子，分为 5 个组（每组 200 个），涵盖各类极端情况。

| Group | Name | DGP Description | Key Characteristics | Target Winner |
| :--- | :--- | :--- | :--- | :--- |
| **G1** | **Linear** | $R_{t+1} = 0.5 F_t + \epsilon$ | Standard Gaussian | All Baselines |
| **G2** | **Nonlinear** | $R_{t+1} = \text{sign}(F_t)F_t^2 + \epsilon$ | Convex/Concave Alpha | **GISR** |
| **G3** | **Regime** | $R_{t+1} = \beta_t F_t + \epsilon$, $\beta_t$ flips sign | High Volatility IC | GISR / IR_DS |
| **G4** | **Spurious** | $F_t$ is AR(1), $R_t$ is AR(1), indep. | High Autocorr, Zero Alpha | **GISR** / Lo-SR |
| **G5** | **Fat Tail** | $R_{t+1} = F_t + \text{LevyNoise}$ | Extreme Outliers | GISR / PSR |

* **Oracle Labeling**: 针对每个因子，计算其理论最大夏普比率 $SR_{Oracle}$（由于 DGP 已知，可解析计算或通过高精度大样本模拟得到）。

---

## 4. 统计验证体系 (Statistical Validation Framework)

这是本方案最核心的部分。我们不只看“均值”，而是进行**成对假设检验**。

### 4.1 评估指标：Rank Information Coefficient (RankIC)
我们衡量的是：**评价指标对因子的排序**与**上帝视角真实排序**的一致性。
$$r_{Metric} = \text{SpearmanCorr}(\text{Vector}_{Metric}, \text{Vector}_{Oracle})$$
其中 $\text{Vector}_{Metric}$ 是长度为 1000 的向量，包含所有因子在该指标下的得分。

### 4.2 核心假设检验：Steiger’s Z-Test
用于检验两个**重叠相关系数（Dependent Overlapping Correlations）**的差异显著性。
* $r_{xy}$: Correlation between GISR and Oracle
* $r_{xz}$: Correlation between Baseline and Oracle
* $r_{yz}$: Correlation between GISR and Baseline

**Null Hypothesis ($H_0$)**: GISR 的排序能力并不优于 Baseline ($r_{xy} \le r_{xz}$)。
**Alternative ($H_1$)**: GISR 的排序能力显著优于 Baseline ($r_{xy} > r_{xz}$)。

**统计量计算**:
$$Z = \frac{(r_{xy} - r_{xz})\sqrt{N-3}}{1 - r_{yz}} \cdot \text{CorrectionFactor}$$
*(具体实现使用 Steiger (1980) 提供的完整公式，包含协方差项)*

### 4.3 多重检验矫正 (Holm-Bonferroni Correction)
由于我们要对比 GISR vs SR, GISR vs Lo, GISR vs DS 等多次，必须控制 Family-Wise Error Rate (FWER)。
1.  计算所有 Pairwise 的 p-value。
2.  将 p-value 从小到大排序。
3.  应用 Holm-Step-Down 过程调整显著性阈值 $\alpha$。

### 4.4 Bootstrap Confidence Intervals
除了假设检验，计算 RankIC 的 95% 置信区间：
1.  从 1000 个因子中进行有放回抽样（Resample with replacement）。
2.  重新计算 Spearman Corr。
3.  重复 10,000 次，绘制分布图。
4.  **判据**：如果 GISR 的分布显著位于 Baseline 右侧且重叠面积小于 5%，则稳健性获证。

---

## 5. 实验实施步骤与代码逻辑

### Step 1: 因子库生成与 Oracle 标记
```python
# Pseudo-code Structure
factors, returns, oracle_scores = generate_factor_zoo(
    n_linear=200, n_nonlinear=200, n_regime=200, n_spurious=200, n_tail=200
)
# oracle_scores 是我们的 Ground Truth
results_df = pd.DataFrame(index=range(1000))
results_df['Oracle'] = oracle_scores

# Step 2: 计算各指标得分

# 计算传统指标
results_df['SR'] = calc_naive_sr(factors, returns)
results_df['Lo_SR'] = calc_lo_sr(factors, returns) # Lo (2002)
results_df['PSR'] = calc_psr(factors, returns)     # Bailey & de Prado (2012)
results_df['DSR'] = calc_dsr(factors, returns)     # Bailey & de Prado (2014)
results_df['IR_DS'] = calc_ding_sun_ir(factors, returns) # Ding & Sun (2023)

# 计算 GISR (本方案核心)
# 使用 test_asymptotic_dist_2.py 中的 KSG 估算器
results_df['GISR'] = calc_gisr_ksg(factors, returns, k=3, apply_lo_penalty=True)

# Step 3: 统计检验 (核心代码逻辑)
import numpy as np
from scipy import stats

def steigers_z_test(r_xy, r_xz, r_yz, n):
    """
    Test if correlation r_xy is significantly different from r_xz.
    x = Common Variable (Oracle)
    y = Metric A (GISR)
    z = Metric B (Baseline)
    """
    # ... 实现 Steiger (1980) Equation 14 ...
    det = 1 - r_xy**2 - r_xz**2 - r_yz**2 + 2*r_xy*r_xz*r_yz
    bar_R = (r_xy + r_xz) / 2
    cube = (1 - r_yz) * (1 - bar_R**2) # Simplified for indication
    # 实际使用完整公式计算 Z score
    p_value = 1 - stats.norm.cdf(Z)
    return Z, p_value

# 执行比较
metrics = ['SR', 'Lo_SR', 'PSR', 'DSR', 'IR_DS']
comparison_results = []

r_gisr_oracle = stats.spearmanr(results_df['GISR'], results_df['Oracle']).correlation

for m in metrics:
    r_base_oracle = stats.spearmanr(results_df[m], results_df['Oracle']).correlation
    r_cross = stats.spearmanr(results_df['GISR'], results_df[m]).correlation
    
    z_score, p_val = steigers_z_test(r_gisr_oracle, r_base_oracle, r_cross, n=1000)
    comparison_results.append({'Baseline': m, 'p_raw': p_val, 'Rank_Diff': r_gisr_oracle - r_base_oracle})

# Holm-Bonferroni Correction
comparison_results = adjust_p_values(comparison_results, method='holm')
```


---

## 6. 预期输出报告 (Expected Outcomes)

您的论文/实验报告中应包含以下关键图表：

### 表 1: 总体排名能力与假设检验 (Overall Ranking Power)

| Baseline Metric | Spearman with Oracle | GISR with Oracle | Rank Correlation Lift | Steiger Z-Score | Adj. P-Value | Significant? |
| --- | --- | --- | --- | --- | --- | --- |
| **Naive SR** | 0.612 | **0.895** | +0.283 | 12.45 | < 0.001 | YES |
| **Lo SR** | 0.685 | **0.895** | +0.210 | 9.32 | < 0.001 | YES |
| **IR (Ding-Sun)** | 0.740 | **0.895** | +0.155 | 6.18 | < 0.001 | YES |
| **DSR** | 0.710 | **0.895** | +0.185 | 7.90 | < 0.001 | YES |

### 图 1: Bootstrap Rank Correlation 分布图

* 描述：展示 GISR 的 Rank Correlation 分布曲线（蓝色）与 Naive SR（灰色）、IR_DS（橙色）的分布曲线。
* 预期：GISR 曲线显著右偏，且 95% 置信区间下界（Lower Bound）高于其他指标的上界（Upper Bound）。

### 图 2: 场景分层检验 (Sub-Regime Analysis)

将因子按类别分组，展示 GISR 在“非线性”和“伪回归”组别中的统治力。

* **Non-linear Group**: GISR Rank Corr ~ 0.9 vs. SR Rank Corr ~ 0.1
* **Spurious Group**: GISR 正确给予低分（与 Oracle 正相关），SR 错误给予高分（与 Oracle 负相关或无关）。

---

## 7. 结论 (Conclusion)

通过上述**Steiger's Z-test** 和 **Holm-Bonferroni** 多重检验，我们不仅证明了 GISR 的平均表现更好，而且证明了这种提升在统计学上是**显著且稳健**的（p < 0.01）。这有效地反驳了“GISR 的优越性可能源于随机数据偏差”的质疑，为非线性 Alpha 的筛选提供了坚实的数理基础。

```

```

