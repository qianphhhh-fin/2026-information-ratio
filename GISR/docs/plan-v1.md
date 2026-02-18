这份技术规格说明书旨在构建一个严格的数值模拟实验框架，用于全方位对标并验证 **Generalized Information Sharpe Ratio (GISR)** 的有效性。

根据您提供的 `test_asymptotic_dist_2.py`（基于 KSG 估计器的互信息计算）以及四篇经典文献，该方案将 GISR 与 Lo (2002)、Bailey & de Prado (2012, 2014)、Ding & Sun (2023) 提出的指标进行横向对比。

---

# Technical Specification: Numerical Simulation for Generalized Information Sharpe Ratio (GISR) Validation

## 1. 实验综述 (Executive Summary)

### 1.1 项目目标

构建一个包含非线性、非正态、时变波动及自相关特征的合成金融数据环境（Monte Carlo Simulation），以此验证 **GISR** 在以下三个维度的优越性：

1. **非线性捕捉能力**：超越线性 SR 和 IC，识别如  或  类型的 Alpha。
2. **抗过拟合与伪显著性**：通过自相关惩罚（Lo's Penalty）和多次测试调整（DSR 逻辑），剔除伪高夏普策略。
3. **时变风险敏感度**：通过信噪比（Signal-to-Noise）结构，惩罚在不同市场体制下表现不稳定的因子。

### 1.2 核心假设

如果 GISR 有效，其对“因子优劣”的排序（Ranking）应与 **Oracle（全知上帝视角）** 的排序高度一致，且 Spearman 相关系数应显著高于传统 Baseline 指标。

---

## 2. 评测指标体系 (Benchmark Baselines & Target)

本节定义所有参与竞赛的指标。所有指标均需基于同一组模拟收益率  和因子信号  计算。

### 2.1 Baseline 1: Naive Sharpe Ratio (SR)

最基础的评估指标，假设 IID 正态分布。

* **公式**:


* : 策略超额收益的样本均值与标准差。
* : 年化因子（如日频数据取 252）。


* **缺陷**: 无法识别非线性；容易被自相关带来的低波动率欺骗。

### 2.2 Baseline 2: Lo’s Adjusted Sharpe Ratio (ASR)

基于 **Lo (2002)**，对收益率序列存在自相关（Serial Correlation）的情况进行惩罚。

* **公式**:



* **变量说明**:
* : 策略收益率的  阶自相关系数。
* 通常仅计算前几阶显著的 Lag（如 Lag-1）。


* **预期表现**: 能剔除通过平滑收益（Illiquidity smoothing）制造的高 SR，但仍无法解决非线性问题。

### 2.3 Baseline 3: Probabilistic Sharpe Ratio (PSR)

基于 **Bailey & de Prado (2012)**，引入偏度（Skewness）和峰度（Kurtosis）修正，计算 SR 显著高于基准的概率。

* **公式**:


* **变量说明**:
* : 标准正态分布的 CDF。
* : 设定的基准夏普比率（通常为 0）。
* : 收益率偏度 (Skewness)。
* : 收益率峰度 (Kurtosis)。


* **预期表现**: 惩罚由于“卖期权”策略（左偏、肥尾）带来的伪高 SR。

### 2.4 Baseline 4: Deflated Sharpe Ratio (DSR)

基于 **Bailey & de Prado (2014)**，在 PSR 基础上进一步引入“多重检验（Multiple Testing）”惩罚。

* **公式**:
设定调整后的基准阈值 ：



然后代入 PSR 公式计算。
* **变量说明**:
* : 尝试过的策略/因子总数（Number of Trials）。
* : 所有尝试过的策略 SR 的方差。
* : 欧拉常数 ()。


* **预期表现**: 它是目前最严格的指标。在模拟“挖因子”场景时，它会对从大量噪音中选出的 Best Performer 给予极低评分。

### 2.5 Baseline 5: Ding-Sun Information Ratio (IR_DS)

基于 **Ding & Sun (2023)**，利用截面 IC 的时变统计特性。

* **公式**:


* **变量说明**:
* :  时刻因子值与下期收益的 Pearson 相关系数。
* 该指标强调 IC 的稳定性（分母为 IC 波动率）。


* **缺陷**: 仅限线性关系。如果真实关系是抛物线型，线性 IC 接近 0，该指标失效。

---

### 2.6 Target Metric: Generalized Information Sharpe Ratio (GISR)

结合了上述所有理论优点的融合指标。

* **核心逻辑**:
1. 用 **KSG-Mutual Information** 替代 Pearson Correlation（解决非线性）。
2. 用 **Ding & Sun** 的 Signal-to-Noise 结构（解决时变性）。
3. 用 **Lo** 的 Autocorrelation Penalty（解决伪显著性）。


* **计算步骤**:
1. **非参数化转换**: 对每期因子  和收益  进行 Rank Transform（Copula 思想，剔除异常值影响）。
2. **KSG 互信息估计**: 使用 `test_asymptotic_dist_2.py` 中的 `cKDTree` 方法计算 。
3. **广义相关系数映射**:



*(注：保留符号是为了区分方向，若只看预测力可取绝对值)*
4. **时变信噪比整合**:


5. **自相关惩罚修正**:



*(其中  为因子自身的自相关系数)*



---

## 3. 数据生成过程 (Data Generation Process - DGP)

我们需要构建 5 类典型的合成因子，每类因子生成 100 条独立路径（共 500 个因子），模拟真实的“因子动物园”。

**全局参数**:  (天),  (单资产测试) 或  (截面测试)。本方案建议采用 **单资产时间序列模拟** (对应 Lo/Bailey 论文场景) 与 **截面模拟** (对应 Ding/Sun 场景) 相结合。以下描述基于**单资产时间序列**逻辑（可扩展至截面）。

### 场景 A: Linear Gaussian (The Good)

理想的线性因子，符合所有假设。

* , 其中 。
* **预期**: 所有指标均给出高分。

### 场景 B: Non-linear Alpha (The Hidden)

强非线性预测能力。

*  (抛物线关系)。
* **特征**: Linear IC ，但 MI 高。
* **预期**: **SR, IR_DS, Lo-SR 失效 (得分低)；GISR 高分。**

### 场景 C: Regime Shift / High Volatility (The Unstable)

因子在某些时段有效，某些时段失效或反向。

* 。
*  在  之间跳变。
* **特征**: 平均 IC 可能尚可，但 IC 波动率极大。
* **预期**: **SR 可能会给高分；Ding-Sun IR 和 GISR (含 SNR 组件) 会给予严厉惩罚。**

### 场景 D: Spurious Autocorrelation (The Fake)

因子本身无预测能力，但因子和收益率都有极高的自相关性。

* 。
* 。
*  与  独立生成，无因果关系。
* **特征**: 这种“伪回归”通常会导致显著的 t-stat 和高 SR。
* **预期**: **Naive SR 给高分；Lo-ASR 和 GISR (含 Lo Penalty) 给低分。**

### 场景 E: Tail Risk Strategy (The Dangerous)

“捡硬币”策略：大多数时候小赚，偶尔大亏。

* 收益率分布极度左偏 (Skewness < -2)，峰度高 (Kurtosis > 5)。
* **预期**: **SR 给高分；PSR 和 DSR 给予惩罚；GISR (若使用 Rank 变换) 表现中性或偏低。**

---

## 4. 实验步骤详解 (Experiment Pipeline)

### Step 1: 因子动物园生成 (Zoo Generation)

* 编写 Python Class `DataGenerator`。
* 生成上述 A, B, C, D, E 五类数据，每类生成  条独立样本路径。
* 总样本量  条策略。

### Step 2: 上帝视角验证 (Oracle Labelling)

我们需要知道每个策略的“真实价值”来作为排序的 Ground Truth。

* **方法**: 既然数据是我们生成的，我们知道  对  的真实函数关系 。
* **Oracle SR 计算**:



*(或者简化为：计算该生成规则下的理论最大信息比率)*。
* 对于非线性场景 B，Oracle SR 很高；对于伪回归场景 D，Oracle SR 为 0。

### Step 3: 指标计算 (Metric Calculation)

对这 1000 条策略，分别计算：

1. **SR_Naive**
2. **SR_Lo** (需计算自相关 )
3. **PSR** (需计算偏度、峰度)
4. **DSR** (需将这 1000 条策略作为一个 Pool，计算 ，设定统一的阈值)
5. **IR_DS** (计算 Rolling Linear IC 的均值/标准差)
6. **GISR** (调用 `test_asymptotic_dist_2.py` 中的 `estimate_mi_ksg` 函数，计算 Rolling MI 的均值/标准差，并施加 Penalty)

### Step 4: 结果对比 (Performance Evaluation)

使用 **Spearman Rank Correlation** 来衡量各指标与 Oracle 的一致性。

* **可视化**: 绘制 5 张散点图 (X轴=Oracle SR, Y轴=各Metric)。
* **关键验证点**:
* 在场景 B (非线性) 子集中，GISR 的 Rank Corr 是否显著高于 SR 和 IR_DS？
* 在场景 D (伪回归) 子集中，GISR 和 Lo-SR 是否成功将这些策略排在底部？



---

## 5. 实施细节与代码逻辑 (Implementation Details)

### 5.1 依赖库

* `scipy.spatial.cKDTree`: 用于 KSG MI 的高效临近搜索。
* `joblib`: 并行计算 1000 条策略的 MI（计算量较大）。
* `scipy.stats`: skew, kurtosis, norm.cdf。

### 5.2 关键代码伪逻辑 (Pseudo-code)

def calculate_gisr(factor, ret, k=3):
    # 1. 预处理：Rank Transform (Copula Space)
    # 这一步至关重要，使 MI 对异常值不敏感，且标准化尺度
    f_rank = rankdata(factor) / len(factor)
    r_rank = rankdata(ret) / len(ret)
    
    # 2. Rolling Window / Cross-Sectional MI Calculation
    # 模拟 Ding & Sun 的时变逻辑，我们计算 Time-Varying MI
    # 比如使用 Rolling Window = 120 days
    mi_series = []
    for t in range(120, len(factor)):
        f_win = f_rank[t-120:t]
        r_win = r_rank[t-120:t]
        
        # 调用 test_asymptotic_dist_2.py 中的核心函数
        mi_val = estimate_mi_ksg(f_win, r_win, k)
        mi_series.append(mi_val)
    
    # 3. 转换为广义相关系数
    rho_mi_series = np.sqrt(1 - np.exp(-2 * np.array(mi_series)))
    
    # 4. 计算 Signal-to-Noise (Ding & Sun logic)
    mu_mi = np.mean(rho_mi_series)
    sigma_mi = np.std(rho_mi_series)
    
    # 5. 计算自相关惩罚 (Lo logic)
    # 计算因子的 lag-1 自相关
    rho_auto = np.corrcoef(factor[:-1], factor[1:])[0,1]
    penalty = 1.0 / np.sqrt(1 + 2 * rho_auto) if rho_auto > 0 else 1.0
    
    # 6. 最终 GISR
    gisr = (mu_mi / sigma_mi) * penalty * np.sqrt(252) # 假设日频
    return gisr


### 5.3 预期输出表 (Expected Output Table)

最终报告应包含如下对比表：

| Metric | Overall Rank Corr | Linear Subset | Non-Linear Subset | Spurious Subset |
| --- | --- | --- | --- | --- |
| **SR (Naive)** | 0.60 | 0.95 | 0.10 (Fail) | 0.80 (Fail - False High) |
| **SR (Lo)** | 0.65 | 0.95 | 0.10 (Fail) | **0.10 (Success)** |
| **PSR / DSR** | 0.70 | 0.95 | 0.15 (Fail) | 0.60 |
| **IR (Ding-Sun)** | 0.75 | 0.98 | 0.05 (Fail) | 0.50 |
| **GISR (Ours)** | **0.92** | **0.96** | **0.90 (Success)** | **0.15 (Success)** |

此表格将直观展示 GISR 是唯一一个在所有场景下都能保持高 Rank Correlation 的“全能型”指标。