import numpy as np
from sklearn.feature_selection import mutual_info_regression
from scipy.stats import rankdata

def calc_mi_legacy(x, y, seed=42):
    """
    Legacy MI calculation method (Single k-NN, no rank transform)
    Used in original implementation.
    """
    if len(x) > 5000:
        idx = np.random.choice(len(x), 5000, replace=False)
        x_mi, y_mi = x[idx], y[idx]
    else:
        x_mi, y_mi = x, y
        
    mi = mutual_info_regression(x_mi.reshape(-1, 1), y_mi, discrete_features=False, random_state=seed)[0]
    return mi

def calc_mi_ensemble(x, y, seed=42, sample_size=20000, n_neighbors_list=[5, 10, 20]):
    """
    Improved MI calculation method:
    1. Rank Transformation (Copula Entropy) for robustness against outliers
    2. Ensemble k-NN (average over multiple k) for stability
    3. Larger sample size
    """
    if len(x) > sample_size:
        idx = np.random.choice(len(x), sample_size, replace=False)
        x_mi, y_mi = x[idx], y[idx]
    else:
        x_mi, y_mi = x, y
        
    # Rank transform for robustness
    x_rank = rankdata(x_mi) / len(x_mi)
    y_rank = rankdata(y_mi) / len(y_mi)
        
    # Ensemble MI: Average over multiple k to reduce variance
    mis = []
    for k in n_neighbors_list:
        mi_k = mutual_info_regression(
            x_rank.reshape(-1, 1), 
            y_rank, 
            discrete_features=False, 
            random_state=seed, 
            n_neighbors=k
        )[0]
        mis.append(mi_k)
    
    mi = np.mean(mis)
    return mi
