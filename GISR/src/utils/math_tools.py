import numpy as np
import scipy.stats as stats
from scipy.special import digamma
from scipy.spatial import cKDTree

# ==========================================
# 1. Basic Estimator (KSG)
# ==========================================
def estimate_mi_ksg(x, y, k=3):
    """
    KSG Mutual Information Estimator
    Adapted from test_asymptotic_dist_2.py
    """
    n = len(x)
    # Tiny noise to break ties (using current numpy random state)
    noise_scale = 1e-10
    x = x + noise_scale * np.random.randn(n)
    y = y + noise_scale * np.random.randn(n)
    
    # Standardization is helpful for KDTree performance/stability
    if np.std(x) > 0:
        x = (x - np.mean(x)) / np.std(x)
    if np.std(y) > 0:
        y = (y - np.mean(y)) / np.std(y)
    
    data = np.stack((x, y), axis=1)
    
    # KDTree Query
    tree = cKDTree(data)
    # query k+1 because the point itself is the 1st nearest neighbor
    distances, _ = tree.query(data, k=k+1, p=np.inf)
    epsilons = distances[:, k]
    
    tree_x = cKDTree(x.reshape(-1, 1))
    tree_y = cKDTree(y.reshape(-1, 1))
    
    # query_ball_point includes the point itself
    nx = tree_x.query_ball_point(x.reshape(-1, 1), epsilons, p=np.inf, return_length=True)
    ny = tree_y.query_ball_point(y.reshape(-1, 1), epsilons, p=np.inf, return_length=True)
    
    # KSG Formula 1 (approx)
    mi = digamma(k) + digamma(n) - np.mean(digamma(nx) + digamma(ny))
    return max(mi, 1e-8)

# ==========================================
# 2. Subsampling Variance
# ==========================================
def get_optimal_sr_stats(x, y, k=3, m_sub=5000, n_boot=50):
    """
    Subsampling to capture variance
    """
    T = len(x)
    if m_sub >= T:
        m_sub = int(0.8 * T) # Fallback
    
    # 1. Full estimation
    mi_point = estimate_mi_ksg(x, y, k=k)
    
    # 2. Subsample estimation
    mi_subs = []
    indices = np.arange(T)
    
    for _ in range(n_boot):
        sub_idx = np.random.choice(indices, size=m_sub, replace=False)
        mi_sub = estimate_mi_ksg(x[sub_idx], y[sub_idx], k=k)
        mi_subs.append(mi_sub)
    
    # Calc variance and scale
    std_sub = np.std(mi_subs, ddof=1)
    scale_factor = np.sqrt(m_sub / T)
    se_mi_full = std_sub * scale_factor
    
    # Delta Method to convert MI variance to SR variance
    # SR = sqrt(exp(2*MI) - 1)
    # d(SR)/d(MI) = exp(2*MI) / SR
    sr_est = np.sqrt(np.exp(2 * mi_point) - 1)
    
    numerator = np.exp(2 * mi_point)
    denominator = sr_est if sr_est > 1e-8 else 1e-8
    gradient = numerator / denominator
    
    se_sr = se_mi_full * gradient
    
    return sr_est, se_sr
