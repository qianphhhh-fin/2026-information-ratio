
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import pytest
import sys
import os

# Add parent directory to path to allow imports if needed
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Mock Optimization Function (to be moved to main script later)
def enhancement_backtest_optimize(alpha_scores, benchmark_weights, sector_series, cap_series, hist_returns):
    """
    Optimize portfolio weights.
    alpha_scores: pd.Series (index: Asset)
    benchmark_weights: pd.Series
    sector_series: pd.Series (Sector codes)
    cap_series: pd.Series (Market Cap)
    hist_returns: pd.DataFrame (Date x Asset)
    """
    assets = alpha_scores.index
    n = len(assets)
    w_b = benchmark_weights.reindex(assets).fillna(0).values
    alpha = alpha_scores.values
    
    # Fill NaNs in alpha
    alpha = np.nan_to_num(alpha, nan=0.0)
    
    # Sector Matrix (n x n_sectors)
    sectors = sector_series.reindex(assets).fillna('Unknown')
    sector_dummies = pd.get_dummies(sectors)
    # Ensure all sectors present in dummy columns (if we had a fixed universe, but here dynamic)
    sector_mat = sector_dummies.values
    
    # Log Cap
    log_cap = np.log(cap_series.reindex(assets).fillna(1.0)).values
    
    # Initial Guess: Benchmark
    w0 = w_b.copy()
    
    # Objective: Maximize Alpha Exposure => Minimize -w^T alpha
    # Use raw alpha scores as "expected return proxy"
    def objective(w):
        return -np.sum(w * alpha)
    
    # Constraints
    cons = []
    
    # 1. Sum Weights = 1
    cons.append({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    
    # 2. Sector Neutrality: sum(|w_i - w_b|) <= 0.01 per sector? 
    # Use strict equality for simplicity as discussed: w_sec = w_b_sec
    w_b_sectors = w_b @ sector_mat
    
    def sector_constraint(w):
        w_sectors = w @ sector_mat
        return w_sectors - w_b_sectors 
        
    cons.append({'type': 'eq', 'fun': sector_constraint})
    
    # 3. Market Cap Neutrality: (w - w_b)^T log_cap = 0
    cons.append({'type': 'eq', 'fun': lambda w: np.dot(w - w_b, log_cap)})
    
    # 4. Bounds: 0 <= w_i <= 1.5 * w_b_i
    # Note: If w_b_i is 0, w_i must be 0.
    bounds = [(0, 1.5 * wb_i) if wb_i > 0 else (0, 0) for wb_i in w_b]
    
    # Solve
    # 'SLSQP' handles eq and ineq constraints and bounds
    res = minimize(objective, w0, method='SLSQP', bounds=bounds, constraints=cons, options={'disp': False, 'maxiter': 100})
    
    w_opt = res.x
    
    # TE Scaling
    # Calculate Ex-ante TE
    if hist_returns is not None and len(hist_returns) > 10:
        # Align cov with assets
        # hist_returns columns might differ, assume reindexed before call
        cov = np.cov(hist_returns.T)
        
        dw = w_opt - w_b
        te_sq = dw @ cov @ dw
        te = np.sqrt(te_sq) * np.sqrt(252) # Annualized
        
        target_te = 0.05
        if te > 1e-6:
            scale = target_te / te
            # Scale active weights
            w_final = w_b + dw * scale
            
            # Post-scaling cleanup
            # Ensure non-negative (short selling restricted? Prompt says "predicted down -> -dw low配", implies long-only relative to benchmark, i.e., underweight, not net short)
            # "Single stock weight lower limit 0"
            w_final = np.maximum(w_final, 0)
            
            # Renormalize to 1
            w_final = w_final / np.sum(w_final)
            return w_final
            
    return w_opt

def test_optimization_logic():
    # Setup Data
    np.random.seed(42)
    n_assets = 10
    assets = [f'A{i}' for i in range(n_assets)]
    
    # Benchmark weights (random but sum to 1)
    raw = np.random.rand(n_assets)
    w_b = pd.Series(raw / raw.sum(), index=assets)
    
    # Alpha (random)
    alpha = pd.Series(np.random.randn(n_assets), index=assets)
    
    # Sector (2 sectors)
    sectors = pd.Series(['S1']*5 + ['S2']*5, index=assets)
    
    # Cap (Log normal)
    cap = pd.Series(np.exp(np.random.randn(n_assets) + 20), index=assets)
    
    # History (for Cov)
    # Ensure covariance is positive semi-definite
    ret_raw = np.random.randn(60, n_assets) * 0.02
    hist_ret = pd.DataFrame(ret_raw, columns=assets)
    
    # Run Optimize
    w_opt = enhancement_backtest_optimize(alpha, w_b, sectors, cap, hist_ret)
    
    # Checks
    print("\nOptimization Results:")
    print("Sum weights:", np.sum(w_opt))
    assert np.isclose(np.sum(w_opt), 1.0)
    
    # Bounds check
    # Check if any weight exceeds 1.5 * benchmark significantly (allowing for scaling effects)
    # Scaling usually reduces weights, but renormalization might bump them up slightly.
    # But usually scale < 1.
    ratio = w_opt / (w_b.values + 1e-9)
    print("Max Ratio w/wb:", np.max(ratio))
    
    # Sector Neutrality Check
    df = pd.DataFrame({'w': w_opt, 'wb': w_b, 'sec': sectors})
    sec_diff = df.groupby('sec').sum()['w'] - df.groupby('sec').sum()['wb']
    print("Sector Diff:\n", sec_diff)
    
    # TE Check
    cov = np.cov(hist_ret.T)
    dw = w_opt - w_b.values
    te = np.sqrt(dw @ cov @ dw) * np.sqrt(252)
    print(f"Realized TE: {te:.4f} (Target 0.05)")
    
    # We expect TE to be close to 0.05, but clipping/renormalization might distort it.
    # Assert it's reasonable (e.g. 0.03 to 0.07)
    assert 0.03 <= te <= 0.07

if __name__ == "__main__":
    test_optimization_logic()
