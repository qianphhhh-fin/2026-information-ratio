
import numpy as np
import scipy.stats as stats
from joblib import Parallel, delayed
from src.utils.math_tools import get_optimal_sr_stats

def run_small_sample_check():
    # Context: Rolling Window Size
    N = 120 
    RHO = 0.0 # Null hypothesis (Spurious/Noise check)
    N_SIM = 1000
    
    # Formula K
    K_FORMULA = int(round(3 * np.log(N))) # ~14
    K_CURRENT = 3
    
    print(f"--- Small Sample Check (N={N}) ---")
    print(f"Formula K = {K_FORMULA} (from 3*ln(N))")
    print(f"Current K = {K_CURRENT}")
    
    # True SR for Rho=0 is 0
    true_sr = 0.0
    
    def sim_trial(k):
        # Generate independent Gaussian (Null)
        x = np.random.normal(0, 1, N)
        y = np.random.normal(0, 1, N)
        
        # Calculate t-stat
        sr_est, se_sr = get_optimal_sr_stats(x, y, k=k, m_sub=int(0.8*N), n_boot=30)
        
        if se_sr < 1e-9: return np.nan
        t_stat = (sr_est - true_sr) / se_sr
        return t_stat

    for k_val in [K_CURRENT, K_FORMULA]:
        np.random.seed(42)
        results = Parallel(n_jobs=-1)(
            delayed(sim_trial)(k_val) for _ in range(N_SIM)
        )
        t_stats = np.array([r for r in results if not np.isnan(r)])
        t_stats = t_stats[np.abs(t_stats) < 6] # Remove outliers
        
        mu = np.mean(t_stats)
        sigma = np.std(t_stats)
        ks_stat, p_val = stats.kstest(t_stats, 'norm')
        
        print(f"\nResults for K={k_val}:")
        print(f"  Mean: {mu:.4f} (Target 0.0)")
        print(f"  Std:  {sigma:.4f} (Target 1.0)")
        print(f"  KS p: {p_val:.4f} (Target > 0.05)")
        
        if abs(mu) < 0.2 and 0.8 < sigma < 1.2:
            print("  -> ACCEPTABLE")
        else:
            print("  -> BIASED/DISTORTED")

if __name__ == "__main__":
    run_small_sample_check()
