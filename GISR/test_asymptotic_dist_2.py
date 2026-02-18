import numpy as np
import scipy.stats as stats
from scipy.special import digamma
from scipy.spatial import cKDTree
from joblib import Parallel, delayed
import seaborn as sns
import matplotlib.pyplot as plt

# ==========================================
# 1. 基础估算器 (KSG) 
# ==========================================
def estimate_mi_ksg(x, y, k):
    """
    KSG 互信息估算
    """
    n = len(x)
    # 极微量抖动 (使用当前的 numpy random state，由外部 seed 控制)
    noise_scale = 1e-10
    x = x + noise_scale * np.random.randn(n)
    y = y + noise_scale * np.random.randn(n)
    
    x = (x - np.mean(x)) / np.std(x)
    y = (y - np.mean(y)) / np.std(y)
    data = np.stack((x, y), axis=1)
    
    # KDTree 查询
    tree = cKDTree(data)
    distances, _ = tree.query(data, k=k+1, p=np.inf)
    epsilons = distances[:, k]
    
    tree_x = cKDTree(x.reshape(-1, 1))
    tree_y = cKDTree(y.reshape(-1, 1))
    
    nx = tree_x.query_ball_point(x.reshape(-1, 1), epsilons, p=np.inf, return_length=True)
    ny = tree_y.query_ball_point(y.reshape(-1, 1), epsilons, p=np.inf, return_length=True)
    
    mi = digamma(k) + digamma(n) - np.mean(digamma(nx) + digamma(ny))
    return max(mi, 1e-8)

# ==========================================
# 2. 核心：Subsampling Variance
# ==========================================
def get_optimal_sr_stats(x, y, k, m_sub=5000, n_boot=50):
    """
    最优方案：Subsampling 捕捉方差
    """
    T = len(x)
    
    # 1. 全量估计
    mi_point = estimate_mi_ksg(x, y, k=k)
    
    # 2. 子样本估计方差
    mi_subs = []
    indices = np.arange(T)
    
    for _ in range(n_boot):
        # 无放回采样 (使用当前的 numpy random state)
        sub_idx = np.random.choice(indices, size=m_sub, replace=False)
        mi_sub = estimate_mi_ksg(x[sub_idx], y[sub_idx], k=k)
        mi_subs.append(mi_sub)
    
    # 计算方差并缩放
    std_sub = np.std(mi_subs, ddof=1)
    scale_factor = np.sqrt(m_sub / T)
    se_mi_full = std_sub * scale_factor
    
    # Delta Method
    sr_est = np.sqrt(np.exp(2 * mi_point) - 1)
    
    numerator = np.exp(2 * mi_point)
    denominator = sr_est 
    gradient = numerator / denominator
    
    se_sr = se_mi_full * gradient
    
    return sr_est, se_sr

# ==========================================
# 3. 模拟主程序 (修改点：增加 seed 参数)
# ==========================================
def simulate_trial_optimal(T, rho, true_sr_info, seed, k ):
    # 【关键】在进程内部设置随机种子
    # 这确保了数据生成、噪声抖动和子采样在每次运行中都是确定的
    np.random.seed(seed)
    
    cov = [[1, rho], [rho, 1]]
    data = np.random.multivariate_normal([0, 0], cov, size=T)
    x, y = data[:, 0], data[:, 1]
    
    # 使用 k=30 (保持和你代码中调用的一致)
    sr_est, se_sr = get_optimal_sr_stats(x, y, k=k, m_sub=5000, n_boot=50)
    
    t_stat = (sr_est - true_sr_info) / se_sr
    return t_stat

def run_golden_check():
    # 参数设置
    T = 100000     
    N_SIM = 1000   
    RHO = 0.5
    GLOBAL_SEED = 42  # 【关键】全局主种子
    K=35
    
    true_mi = -0.5 * np.log(1 - RHO**2)
    true_sr = np.sqrt(np.exp(2 * true_mi) - 1)
    
    print(f"--- Golden Standard Check (Reproducible) ---")
    print(f"Global Seed: {GLOBAL_SEED}")
    print(f"k={K}, Subsampling (Correct Variance)")
    print("Goal: Mean ~ 0.00, Std ~ 1.00")
    
    # 【关键】生成确定性的种子列表
    # 每个任务会分到一个独一无二的种子
    seeds = [GLOBAL_SEED + i for i in range(N_SIM)]
    
    results = Parallel(n_jobs=-1, verbose=5)(
        delayed(simulate_trial_optimal)(T, RHO, true_sr, seed, k=K) 
        for seed in seeds
    )
    t_stats = np.array(results)
    
    # 剔除极个别离群点
    t_stats = t_stats[np.abs(t_stats) < 6]
    
    # ---------------- 绘图 ----------------
    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 1)
    sns.histplot(t_stats, stat="density", bins=40, kde=True, 
                 color="#1F618D", edgecolor='white', alpha=0.8, label="Optimal t-stat")
    
    x_axis = np.linspace(-4, 4, 1000)
    plt.plot(x_axis, stats.norm.pdf(x_axis), 'r--', linewidth=3, label="Standard Normal N(0,1)")
    
    mu = np.mean(t_stats)
    sigma = np.std(t_stats)
    ks_stat, ks_pval = stats.kstest(t_stats, 'norm')
    
    # 判定
    is_good = (abs(mu) < 0.1) and (0.95 < sigma < 1.05)
    box_color = "#D5F5E3" if is_good else "#FADBD8"
    
    info_text = f"Mean: {mu:.3f}\nStd:  {sigma:.3f}\nKS p: {ks_pval:.3f}"
    plt.text(-3.8, 0.35, info_text, 
             bbox=dict(boxstyle="round", facecolor=box_color, alpha=0.9))
    
    plt.title(f"Golden Standard Distribution (k={K})\nExpected: Mean~0, Std~1", fontsize=12)
    plt.legend()
    
    plt.subplot(1, 2, 2)
    stats.probplot(t_stats, dist="norm", plot=plt)
    plt.title("Q-Q Plot")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_golden_check()