# 基于信息论的非线性Alpha挖掘：实证研究方案 (Empirical Design)

## 1. 研究背景与核心假设 (Introduction)

传统的量化因子挖掘（Factor Mining）高度依赖线性统计工具，如皮尔逊相关系数（Pearson IC）和线性回归（OLS）。然而，现代金融市场具有显著的**非线性（Non-linear）**和**动态时变（Time-varying）**特征。许多高价值的Alpha信号（如波动率溢价、反转崩溃、流动性危机等）在本质上是非线性的。

本研究的核心假设是：
> **Hypothesis:** 存在大量“隐形Alpha因子”，它们与未来收益率的线性相关性（IC）接近于零，但互信息（Mutual Information）显著为正。通过信息论工具，我们可以识别、提炼并复活这些被传统线性框架“误杀”的因子。

---

## 2. 理论框架与测度指标 (Theoretical Framework)

本研究构建了一套基于信息论的非线性评估体系，旨在填补传统线性指标的盲区。

### 2.1 传统线性基准 (Linear Benchmarks)

作为对照组，我们使用业界标准的线性指标：

**2.1.1 信息系数 (Information Coefficient, IC)**
衡量因子值 $X$ 与未来收益率 $Y$ 之间的线性相关程度。
$$IC = \rho(X, Y) = \frac{Cov(X, Y)}{\sigma_X \sigma_Y}$$
* **局限性：** 当关系为 $Y = X^2$ 或 $Y = |X|$ 时，$IC \approx 0$，导致因子被错误剔除。

**2.1.2 秩信息系数 (Rank IC)**
衡量变量排名的单调相关性。
$$RankIC = \rho(rank(X), rank(Y))$$
* **局限性：** 虽然对异常值鲁棒，但依然无法捕捉非单调（Non-monotonic）的非线性关系（如微笑曲线）。

### 2.2 信息论核心测度 (Information-Theoretic Metrics)

我们引入香农信息论（Shannon Information Theory）作为探测非线性关系的“声纳”。

**2.2.1 互信息 (Mutual Information, MI)**
互信息 $I(X; Y)$ 衡量了变量 $X$ 中包含关于 $Y$ 的信息总量，无论这种关系是线性的、非线性的、甚至是非函数形式的。

对于连续随机变量 $X$ 和 $Y$，互信息定义为：
$$I(X; Y) = \int_{\mathcal{X}} \int_{\mathcal{Y}} p(x, y) \log \left( \frac{p(x, y)}{p(x)p(y)} \right) dx dy$$
其中，$p(x,y)$ 是联合概率密度函数，$p(x)$ 和 $p(y)$ 是边缘概率密度函数。

* **计算方法：** 为避免直方图离散化带来的误差，本研究采用 **KSG估计器 (Kraskov-Stögbauer-Grassberger Estimator)**，基于 $k$-最近邻（$k$-NN）距离进行无偏估计：
    $$\hat{I}(X;Y) = \psi(k) - \frac{1}{N} \sum_{i=1}^N [\psi(n_{x}(i) + 1) + \psi(n_{y}(i) + 1)] + \psi(N)$$
    其中 $\psi(\cdot)$ 是Digamma函数，$n_x(i)$ 是在 $X$ 子空间中距离第 $i$ 个点小于 $\epsilon_i/2$ 的邻居数。

**2.2.2 信息夏普比率 (Information Sharpe Ratio, ISR)**
这是本研究提出的核心创新指标，旨在将抽象的“比特（Bits）”转化为金融直觉的“夏普比率”。
基于 Kelly 公式与连续时间金融理论，如果一个策略能完全提取因子 $X$ 中的所有信息，其理论可达到的最大夏普比率上限（Theoretical Limit）为：

$$ISR = \sqrt{2 \cdot I(X; Y) \cdot 252}$$
*(注：此处假设 $I(X;Y)$ 单位为 nats，且年化因子为 252)*

* **物理含义：** ISR 代表了该因子的“含金量上限”。如果 $ISR = 3.0$ 但实盘 $SR = 0.5$，说明挖掘算法效率低下，而非因子本身无效。

**2.2.3 广义信息相关系数 (Entropy-based Correlation, ENIC)**
为了与传统 IC 进行直观对比，我们将 MI 映射到 $[0, 1]$ 区间，构建广义相关系数：
$$\rho_{entropy} = \sqrt{1 - e^{-2 I(X; Y)}}$$
* **特性：** 若 $X, Y$ 为双变量正态分布，则 $\rho_{entropy} = |IC|$。若存在非线性关系，则 $\rho_{entropy} > |IC|$。

---

## 3. 数据与因子库 (Data & Factor Zoo)

### 3.1 数据来源 (Data Source)
* **样本池：** 沪深300指数成分股（动态调整或最新成分）。
* **时间跨度：** 2021年1月1日 - 2025年12月31日（避开2014/2021行业分类剧变期，聚焦最新市场微观结构）。
* **频率：** 日频（Daily）。
* **字段：** 开盘价(Open)、最高价(High)、最低价(Low)、收盘价(Close)、成交量(Volume)、成交额(Amount)。
* **关键衍生字段：** 成交量加权平均价 (VWAP) = Amount / Volume。所有价格均为后复权（Backward Adjusted）。

### 3.2 因子库构建 (Factor Construction)
本研究选取 **WorldQuant Alpha 101** 作为标准因子库。
* **选择理由：** 该因子库涵盖了动量、反转、波动率、流动性等多种逻辑，且包含大量复杂的非线性运算（如 nested ranking, correlation of ranks），是检验非线性探测能力的最佳试金石。
* **算子实现：** 基于 Pandas 实现标准化算子库：
    * `ts_rank(x, d)`: 时序滚动排名。
    * `rank(x)`: 每日截面排名（Cross-sectional Rank）。
    * `correlation(x, y, d)`: 滚动相关系数。
    * `decay_linear(x, d)`: 线性衰减加权。

---

## 4. 实验设计 (Experimental Design)

实验分为三个递进阶段，旨在从“发现”到“验证”再到“利用”。

### 4.1 第一阶段：全量扫描与象限分类 (The Screening)
**目标：** 绘制“因子体检图谱”，识别隐形Alpha。

1.  **计算因子值：** 对 Alpha 101 中的约 80+ 个可计算因子，生成日频因子暴露度矩阵。
2.  **指标计算：** 对每个因子 $F_i$，计算其与 $T+1$ 日收益率 $R_{t+1}$ 的统计量：
    * $IC_i$ (Pearson Correlation)
    * $MI_i$ (Mutual Information)
    * $ISR_i$ (Information Sharpe Ratio)
3.  **四象限分类：** 以 $|IC|$ 为横轴，$MI$ 为纵轴，将因子投射到平面上。
    * **Q1 (显性Alpha):** High $|IC|$, High $MI$ —— 传统的好因子。
    * **Q2 (噪音):** Low $|IC|$, Low $MI$ —— 无效因子。
    * **Q3 (隐形Alpha):** **Low $|IC|$, High $MI$** —— 本研究的重点捕获对象。
    * **Q4 (理论不可能):** High $|IC|$, Low $MI$ —— 违背数据处理不等式，不应存在。

### 4.2 第二阶段：非线性结构识别 (Structure Identification)
**目标：** 针对 Q3 象限的典型因子，打开“黑盒”，看清其非线性结构。

1.  **可视化诊断：** 绘制因子值 $X$ 与未来收益 $Y$ 的散点图（Scatter Plot）及核密度估计图。
2.  **非线性形态拟合：** 使用局部加权回归（Lowess）或多项式拟合，识别具体的非线性形态：
    * **U型/倒U型 (U-Shape):** 暗示波动率溢价或极端反转逻辑（如“物极必反”）。
    * **S型/阶梯型 (Sigmoid):** 暗示阈值触发逻辑（如“突破策略”）。
    * **分段线性 (Piecewise):** 暗示不同市场状态下的非对称反应。

### 4.3 第三阶段：因子复活与策略回测 (Resurrection & Backtesting)
**目标：** 证明 ISR 指标不仅具有统计意义，还能带来真实的超额收益。

选取 1-2 个典型的“隐形Alpha”因子（例如 Alpha 098 或 Alpha 006），构建对比策略：

1.  **基准策略 (Linear Strategy):**
    * 权重：$w_t \propto Z\text{-}score(F_t)$
    * 逻辑：传统的线性多空策略。
    * 预期：Sharpe Ratio $\approx 0$，净值曲线无趋势。

2.  **增强策略 (Non-linear Strategy):**
    * **方法 A (显式变换):** 若发现 U 型关系，令 $F'_t = (F_t - \mu)^2$。
    * **方法 B (树模型提炼):** 训练一个单特征的 XGBoost 模型：$F'_{t} = Model(F_t)$。
    * 权重：$w_t \propto Z\text{-}score(F'_t)$
    * 逻辑：基于信息论指引的非线性策略。
    * 预期：Sharpe Ratio 显著提升，接近 ISR 的理论预测值。

---

## 5. 预期结果与学术贡献 (Expected Outcomes)

### 5.1 预期图表
1.  **IC-MI 散点图:** 清晰展示大量因子聚集在“低IC、高MI”的区域，证明线性指标的系统性失效。
2.  **非线性关系图:** 展示某个具体因子（如 VWAP 相关因子）呈现完美的抛物线关系，解释为何 Linear IC 为 0。
3.  **净值对比图:** “复活”后的策略净值曲线大幅跑赢原始线性策略，且回撤显著降低。

### 5.2 核心贡献
1.  **方法论创新:** 提出并验证了 $ISR = \sqrt{2 \cdot MI \cdot 252}$ 这一连接信息论与投资实战的桥梁指标。
2.  **实证发现:** 在 A 股市场证实了 WorldQuant Alpha 101 中存在大量被低估的非线性信号，尤其是在价量相关性（Correlation）和波动率（Volatility）类因子中。
3.  **实践价值:** 提供了一套低成本、高效率的“因子初筛框架”，可在无需训练昂贵深度学习模型的情况下，快速识别因子的潜在价值。

---

## 6. 附录：核心代码逻辑 (Pseudo Code)

```python
# 核心指标计算逻辑
def evaluate_factor_potential(factor_values, future_returns):
    # 1. 线性能力
    linear_ic, _ = pearsonr(factor_values, future_returns)
    
    # 2. 信息总量 (KSG Estimator)
    mi_score = mutual_info_regression(
        factor_values.reshape(-1, 1), 
        future_returns, 
        discrete_features=False, 
        n_neighbors=5
    )[0]
    
    # 3. 理论上限 (Information Sharpe Ratio)
    isr = np.sqrt(2 * mi_score * 252)
    
    return {
        "IC": linear_ic,
        "MI": mi_score,
        "ISR": isr,
        "Type": classify_quadrant(linear_ic, mi_score)
    }

def classify_quadrant(ic, mi):
    if abs(ic) < 0.03 and mi > 0.02:
        return "Hidden Alpha (Target)"
    elif abs(ic) > 0.05:
        return "Linear Alpha"
    else:
        return "Noise"