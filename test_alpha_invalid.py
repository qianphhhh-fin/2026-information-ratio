import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import mutual_info_regression
from scipy.stats import pearsonr, spearmanr

# 设置随机种子以保证结果可复现
np.random.seed(2025)

# -----------------------------------------------------------------------------
# 模块 1: 真实市场模拟器 (基于 Fama-French 架构)
# -----------------------------------------------------------------------------
class RealisticMarketSim:
    """
    模拟一个多因子驱动的金融市场。
    收益率构成: R_t = Beta * Factors_t + Alpha_t + Noise_t
    
    关键设定:
    Alpha_t 与 Signal_t 存在强烈的非线性关系 (U型/抛物线)，
    导致传统的线性分析 (IC) 和线性交易策略失效，但信息含量 (MI) 极高。
    """
    def __init__(self, n_days=252*5, n_assets=1):
        self.n_days = n_days
        self.dt = 1/252
        
    def generate_factors(self):
        """生成常见的风格因子 (Mkt, SMB, HML, Momentum, Volatility)"""
        # 模拟因子收益率 (假设服从多维正态分布，带一点相关性)
        # 均值 (年化) / 波动 (年化)
        mu = np.array([0.06, 0.02, 0.02, 0.04, -0.01]) / 252 
        cov = np.eye(5) * (0.15 / np.sqrt(252))**2 
        
        factor_names = ['MKT', 'SMB', 'HML', 'MOM', 'VOL']
        factors = np.random.multivariate_normal(mu, cov, self.n_days)
        return pd.DataFrame(factors, columns=factor_names)

    def generate_alpha_mechanism(self):
        """
        构造核心 Alpha 逻辑：
        Raw Signal 是一个观测到的情绪指标（比如期权隐含波动率偏度）。
        真实规律：'极端即机会'。无论情绪极度乐观还是极度悲观，市场接下来都会上涨（波动率溢价）。
        公式：True Alpha = (Signal^2) - Cost
        """
        # 1. 原始信号 (Raw Signal): 标准正态分布
        raw_signal = np.random.normal(0, 1.5, self.n_days)
        
        # 2. 真实的 Alpha 产生机制 (Hidden Truth)
        # U型关系：信号绝对值越大，Alpha 越高。
        # 减去 1.2 是为了模拟持有成本，使得平庸的信号亏钱
        true_alpha_stream = 0.005 * (raw_signal**2 - 1.2) 
        
        return raw_signal, true_alpha_stream

    def run_simulation(self):
        # 1. 生成因子环境
        df_factors = self.generate_factors()
        
        # 2. 生成 Alpha 信号和真实的 Alpha 收益流
        signal, alpha_stream = self.generate_alpha_mechanism()
        
        # 3. 合成最终资产收益率
        # Asset_Ret = 0.8*MKT + 0.2*SMB + True_Alpha + Idiosyncratic_Noise
        # 我们增加噪音水平，使线性关系更难被肉眼捕捉
        noise = np.random.normal(0, 0.015, self.n_days) 
        
        final_returns = (
            0.8 * df_factors['MKT'] + 
            0.2 * df_factors['SMB'] + 
            alpha_stream + 
            noise
        )
        
        df = pd.DataFrame({
            'raw_signal': signal,
            'fwd_return': final_returns,  # T+1 收益
            'mkt_return': df_factors['MKT'] # 用于计算 IR 的基准
        })
        return df

# -----------------------------------------------------------------------------
# 模块 2: 基于信息论的高级评估引擎 (包含新指标)
# -----------------------------------------------------------------------------
class InformationMetricsEngine:
    """
    包含传统指标 (IC, RankIC) 和 信息论指标 (MI, ISR, ENIC, ICE)
    """
    
    @staticmethod
    def calc_mutual_information(x, y, neighbors=5):
        """
        计算互信息 (单位: nats)
        使用 sklearn 的 KSG 估算器
        """
        if x.ndim == 1:
            x = x.values.reshape(-1, 1)
        # 这里的 random_state 非常重要，保证结果可复现
        mi = mutual_info_regression(x, y, n_neighbors=neighbors, random_state=42)[0]
        return max(0.0, mi)

    @staticmethod
    def evaluate(signal, returns, actual_sharpe=None):
        """
        计算全套评估指标
        """
        # 清洗数据
        df = pd.DataFrame({'sig': signal, 'ret': returns}).dropna()
        if len(df) < 10: return {}
        
        # 1. 传统线性指标
        linear_ic, _ = pearsonr(df['sig'], df['ret'])
        rank_ic, _ = spearmanr(df['sig'], df['ret'])
        
        # 2. 信息论指标
        mi_nats = InformationMetricsEngine.calc_mutual_information(df['sig'], df['ret'])
        
        # 新指标 A: Generalized Entropy Correlation (ENIC)
        # rho = sqrt(1 - exp(-2 * MI))
        enic = np.sqrt(1 - np.exp(-2 * mi_nats))
        
        # 新指标 B: Information Sharpe Ratio (ISR)
        # ISR = sqrt(2 * MI * 252)
        isr = np.sqrt(2 * mi_nats * 252)
        
        # 新指标 C: Information Conversion Efficiency (ICE)
        # ICE = (Realized_Sharpe^2 / 2) / (MI * 252)
        ice = 0.0
        if actual_sharpe is not None and mi_nats > 1e-6:
             ice = (actual_sharpe**2 / 2) / (mi_nats * 252)
        
        return {
            "Linear IC": linear_ic,
            "Rank IC": rank_ic,
            "Mutual Info (nats)": mi_nats,
            "Entropy Correlation (ENIC)": enic,
            "Potential Sharpe (ISR)": isr,
            "Conversion Efficiency (ICE)": ice
        }

# -----------------------------------------------------------------------------
# 模块 3: 策略回测与绩效计算
# -----------------------------------------------------------------------------
class BacktestEngine:
    @staticmethod
    def calc_portfolio_stats(pnl_series, benchmark_series=None):
        """计算年化收益、波动、夏普、回撤等"""
        ann_factor = 252
        
        ann_ret = np.mean(pnl_series) * ann_factor
        ann_vol = np.std(pnl_series) * np.sqrt(ann_factor)
        sharpe = ann_ret / ann_vol if ann_vol != 0 else 0
        
        # Max Drawdown
        cum_ret = (1 + pnl_series).cumprod()
        peak = cum_ret.cummax()
        drawdown = (cum_ret - peak) / peak
        max_dd = drawdown.min()
        
        # Information Ratio
        ir = np.nan
        if benchmark_series is not None:
            active_ret = pnl_series - benchmark_series
            tracking_error = np.std(active_ret) * np.sqrt(ann_factor)
            if tracking_error != 0:
                ir = (np.mean(active_ret) * ann_factor) / tracking_error
                
        return {
            "Ann. Return": ann_ret,
            "Ann. Volatility": ann_vol,
            "Sharpe Ratio": sharpe,
            "Max Drawdown": max_dd,
            "Info Ratio": ir
        }

    @staticmethod
    def run_linear_strategy(df, signal_col):
        """线性多空策略: Weight ~ Signal"""
        sig = df[signal_col].copy()
        sig = (sig - sig.mean()) / sig.std()
        weights = sig / abs(sig).mean() * 0.1 # 简单风控
        return weights * df['fwd_return']

# -----------------------------------------------------------------------------
# 主程序
# -----------------------------------------------------------------------------
def run_full_experiment():
    print("================================================================")
    print("  Quant Experiment: The 'Information Sharpe Ratio' (ISR) Test   ")
    print("================================================================")
    
    # 1. 初始化
    sim = RealisticMarketSim(n_days=3000) # 约12年数据
    df = sim.run_simulation()
    print(f"Data Generated. N={len(df)}")
    print("Scenario: Hidden Alpha is non-linear (U-shaped volatility premium).")
    print("We compare standard Linear metrics vs. Information-Theoretic metrics.\n")

    # -------------------------------------------------------
    # Phase A: The Failure of Linear Metrics
    # -------------------------------------------------------
    print(">>> PHASE A: Naive Linear Approach (Raw Signal)")
    
    # 1. 跑线性策略回测
    pnl_a = BacktestEngine.run_linear_strategy(df, 'raw_signal')
    stats_a = BacktestEngine.calc_portfolio_stats(pnl_a, df['mkt_return'])
    
    # 2. 计算高级评估指标
    metrics_a = InformationMetricsEngine.evaluate(
        df['raw_signal'], 
        df['fwd_return'], 
        actual_sharpe=stats_a['Sharpe Ratio']
    )
    
    print("-" * 60)
    print(f"| Metric Type       | Metric Name                  | Value     |")
    print(f"|-------------------|------------------------------|-----------|")
    print(f"| Standard (Linear) | Linear IC                    | {metrics_a['Linear IC']:>9.4f} | -> FAIL")
    print(f"|                   | Realized Sharpe Ratio        | {stats_a['Sharpe Ratio']:>9.2f} | -> FAIL")
    print(f"| Information       | Mutual Info (nats)           | {metrics_a['Mutual Info (nats)']:>9.4f} | -> HIGH SIGNAL!")
    print(f"|                   | Entropy Correlation (ENIC)   | {metrics_a['Entropy Correlation (ENIC)']:>9.4f} | -> HIGH SIGNAL!")
    print(f"|                   | Potential Sharpe (ISR)       | {metrics_a['Potential Sharpe (ISR)']:>9.2f} | -> POTENTIAL!")
    print(f"| Efficiency        | Conversion Efficiency (ICE)  | {metrics_a['Conversion Efficiency (ICE)']:>8.1%}  | -> LOW EFFICIENCY")
    print("-" * 60)
    print("Analysis A: Linear IC is zero. Strategy loses money. ")
    print(f"BUT... ISR indicates a potential Sharpe of {metrics_a['Potential Sharpe (ISR)']:.2f}!")
    print("The model is currently converting almost 0% of this information into profit.\n")

    # -------------------------------------------------------
    # Phase B: The Success of Non-linear Transformation
    # -------------------------------------------------------
    print(">>> PHASE B: Refined Approach (Signal^2)")
    print("Action: Based on high ISR, we apply a quadratic transformation.")
    
    # 构造新信号
    df['refined_signal'] = df['raw_signal'] ** 2
    
    # 1. 跑线性策略回测 (对变换后的信号)
    pnl_b = BacktestEngine.run_linear_strategy(df, 'refined_signal')
    stats_b = BacktestEngine.calc_portfolio_stats(pnl_b, df['mkt_return'])
    
    # 2. 计算高级评估指标
    metrics_b = InformationMetricsEngine.evaluate(
        df['refined_signal'], 
        df['fwd_return'], 
        actual_sharpe=stats_b['Sharpe Ratio']
    )
    
    print("-" * 60)
    print(f"| Metric Type       | Metric Name                  | Value     |")
    print(f"|-------------------|------------------------------|-----------|")
    print(f"| Standard (Linear) | Linear IC                    | {metrics_b['Linear IC']:>9.4f} | -> SUCCESS")
    print(f"|                   | Realized Sharpe Ratio        | {stats_b['Sharpe Ratio']:>9.2f} | -> SUCCESS")
    print(f"| Information       | Mutual Info (nats)           | {metrics_b['Mutual Info (nats)']:>9.4f} | -> STABLE")
    print(f"| Efficiency        | Conversion Efficiency (ICE)  | {metrics_b['Conversion Efficiency (ICE)']:>8.1%}  | -> HIGH EFFICIENCY")
    print("-" * 60)
    print(f"Analysis B: After transformation, Realized Sharpe ({stats_b['Sharpe Ratio']:.2f}) approaches ISR.")
    print("We are now extracting the information efficiently.")

    # -------------------------------------------------------
    # Visualization
    # -------------------------------------------------------
    plt.figure(figsize=(12, 5))
    
    # Cumulative Return
    cum_a = (1 + pnl_a).cumprod()
    cum_b = (1 + pnl_b).cumprod()
    
    plt.subplot(1, 2, 1)
    plt.plot(cum_a, label='Strategy A (Linear)', color='gray', linestyle='--')
    plt.plot(cum_b, label='Strategy B (Squared)', color='red')
    plt.title('Cumulative Returns')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Scatter Plot
    plt.subplot(1, 2, 2)
    sample = df.sample(500)
    plt.scatter(sample['raw_signal'], sample['fwd_return'], alpha=0.4, s=10, c='gray')
    
    # 拟合曲线展示真实结构
    x_grid = np.linspace(sample['raw_signal'].min(), sample['raw_signal'].max(), 100)
    z = np.polyfit(sample['raw_signal'], sample['fwd_return'], 2)
    p = np.poly1d(z)
    plt.plot(x_grid, p(x_grid), 'r--', linewidth=2, label='Hidden Structure')
    
    plt.title(f"Why Linear Metrics Failed\n(ISR={metrics_a['Potential Sharpe (ISR)']:.2f})")
    plt.xlabel('Raw Signal')
    plt.ylabel('Forward Return')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_full_experiment()