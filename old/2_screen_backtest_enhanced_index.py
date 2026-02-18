import pandas as pd
import numpy as np
import os
import sys
import json
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from alpha101_lib import Alphas
from old.nlin_trans import NonlinearTransforms
from alpha_config import FAST_ALPHA
from MI import calc_mi_ensemble
import warnings

# Configuration
warnings.filterwarnings('ignore')
RESULT_DIR = "result"
ENHANCE_DIR = os.path.join(RESULT_DIR, "enhancement")
os.makedirs(ENHANCE_DIR, exist_ok=True)
SEED = 42
np.random.seed(SEED)

# Constants
T1_START = "2020-01-01"
T1_END = "2021-12-31"
T2_START = "2022-02-01" 
T2_END = "2023-12-31"

def load_data(csv_path):
    print(f"📂 Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    df['Date'] = pd.to_datetime(df['Date'])
    
    data_dict = {}
    fields_map = {
        'Open': ['Open', 'open', 'S_DQ_OPEN'],
        'High': ['High', 'high', 'S_DQ_HIGH'],
        'Low': ['Low', 'low', 'S_DQ_LOW'],
        'Close': ['Close', 'close', 'S_DQ_CLOSE'],
        'Volume': ['Volume', 'volume', 'S_DQ_VOLUME'],
        'Amount': ['Amount', 'amount', 'S_DQ_AMOUNT'],
        'VWAP': ['VWAP', 'vwap', 'S_DQ_AVGPRICE', 'S_DQ_VWAP']
    }
    
    for std_name, potential_names in fields_map.items():
        for col in potential_names:
            if col in df.columns:
                data_dict[std_name.lower()] = df.pivot(index='Date', columns='Asset', values=col).ffill()
                break
                
    if 'close' in data_dict:
        data_dict['returns'] = data_dict['close'].pct_change()
        data_dict['fwd_returns'] = data_dict['close'].pct_change().shift(-1)
    else:
        raise ValueError("Close price missing")
        
    return data_dict

def get_period_data(data_dict, start_date, end_date):
    filtered_dict = {}
    mask = (data_dict['close'].index >= start_date) & (data_dict['close'].index <= end_date)
    for k, v in data_dict.items():
        filtered_dict[k] = v.loc[mask]
    return filtered_dict

def enhancement_generate_metadata(assets):
    np.random.seed(42)
    sectors_list = [f'Sector_{i}' for i in range(1, 11)]
    asset_sectors = np.random.choice(sectors_list, size=len(assets))
    asset_caps = np.exp(np.random.randn(len(assets)) * 1.5 + 20)
    metadata = pd.DataFrame({'Sector': asset_sectors, 'Cap': asset_caps}, index=assets)
    return metadata

def enhancement_backtest_optimize_fast(alpha, w_b, sector_mat, log_cap, bounds, cons_templates, hist_returns=None):
    alpha = np.nan_to_num(alpha, nan=0.0)
    w0 = w_b.copy()
    
    # Objective: Maximize Alpha exposure
    def objective(w): return -np.sum(w * alpha)
    def jac_objective(w): return -alpha
    
    # Reconstruct constraints using pre-computed matrices
    # Constraints need to be reconstructed because 'args' in constraints dict is not always supported or cleaner this way
    # Actually, we can define them once if we use global or closure, but here we pass matrices
    
    cons = []
    # Fully invested
    cons.append({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0, 'jac': lambda w: np.ones_like(w)})
    
    # Sector Neutral
    # w @ S - wb @ S = 0
    # Gradient w.r.t w is S
    w_b_sectors = w_b @ sector_mat
    cons.append({'type': 'eq', 'fun': lambda w: (w @ sector_mat) - w_b_sectors, 'jac': lambda w: sector_mat.T})
    
    # Market Cap Neutral
    # (w - wb) @ L = 0
    # Gradient is L
    cons.append({'type': 'eq', 'fun': lambda w: np.dot(w - w_b, log_cap), 'jac': lambda w: log_cap})
    
    try:
        # SLSQP with Jacobian is MUCH faster
        res = minimize(objective, w0, method='SLSQP', jac=jac_objective, bounds=bounds, constraints=cons, options={'disp': False, 'maxiter': 20})
        w_opt = res.x
    except:
        return w_b
    
    # TE Control (Post-optimization scaling) - This part is fast enough
    if hist_returns is not None and len(hist_returns) > 20:
        try:
            hist_vals = hist_returns.values
            if hist_vals.shape[1] == len(w_opt):
                cov = np.cov(hist_vals.T)
                dw = w_opt - w_b
                te_sq = dw @ cov @ dw
                if te_sq > 0:
                    te = np.sqrt(te_sq) * np.sqrt(252)
                    target_te = 0.05
                    if te > 1e-4:
                        scale = target_te / te
                        # Linear scaling of active weights
                        w_final = w_b + dw * scale
                        w_final = np.maximum(w_final, 0)
                        w_final = w_final / np.sum(w_final)
                        return w_final
        except:
            pass
            
    return w_opt

def enhancement_backtest_run_strategy(alpha_name, alpha_df, returns_df, metadata, benchmark_weights=None):
    dates = alpha_df.index
    assets = alpha_df.columns
    
    if benchmark_weights is None:
        cap_vals = metadata['Cap'].values
        wb_static = cap_vals / np.sum(cap_vals)
        benchmark_weights = pd.Series(wb_static, index=assets)
    
    portfolio_values = [1.0]
    daily_returns = []
    
    rolling_window = 60
    start_idx = rolling_window
    
    # Check if data is enough
    if len(dates) <= start_idx:
        return None, None
        
    # Pre-calculate Optimization Constants
    w_b_arr = benchmark_weights.reindex(assets).fillna(0.0).values
    
    sectors = metadata['Sector'].reindex(assets).fillna('Unknown')
    sector_dummies = pd.get_dummies(sectors)
    sector_mat = sector_dummies.values
    
    log_cap = np.log(metadata['Cap'].reindex(assets).fillna(1.0)).values
    
    bounds = [(0, 1.5 * wb_i) if wb_i > 0 else (0, 0) for wb_i in w_b_arr]
    
    for i in range(start_idx, len(dates)-1):
        # date = dates[i]
        scores = alpha_df.iloc[i].values
        hist_ret = returns_df.iloc[i-rolling_window:i]
        
        w_opt = enhancement_backtest_optimize_fast(
            scores, w_b_arr, sector_mat, log_cap, bounds, None, hist_ret
        )
        
        day_ret_vec = returns_df.iloc[i+1].fillna(0.0).reindex(assets).fillna(0.0).values
        port_ret = np.sum(w_opt * day_ret_vec)
        
        daily_returns.append(port_ret)
        current_value = portfolio_values[-1] * (1 + port_ret)
        portfolio_values.append(current_value)
        
    bmk_rets = (returns_df.iloc[start_idx+1:] * benchmark_weights).sum(axis=1)
    rets_series = pd.Series(daily_returns, index=dates[start_idx+1:])
    bmk_rets = bmk_rets.reindex(rets_series.index).fillna(0.0)
    
    return rets_series, bmk_rets

def calculate_enhancement_metrics(rets, bmk):
    if rets is None or bmk is None or len(rets) == 0:
        return None
        
    excess = rets - bmk
    ann_ret = excess.mean() * 252
    te = excess.std() * np.sqrt(252)
    ir = ann_ret / te if te > 0 else 0
    cum = (1 + rets).cumprod()
    max_dd = (1 - cum / cum.cummax()).max()
    win_rate = (excess > 0).mean()
    
    return {
        'AnnExcess': ann_ret,
        'TE': te,
        'IR': ir,
        'MaxDD': max_dd,
        'WinRate': win_rate
    }

def run_enhancement_backtest():
    print("🚀 Starting Enhanced Index Backtest (Fast Mode)...")
    
    full_data = load_data("alpha101_data.csv")
    t1_data = get_period_data(full_data, T1_START, T1_END)
    t2_data = get_period_data(full_data, T2_START, T2_END)
    
    assets = full_data['close'].columns
    metadata = enhancement_generate_metadata(assets)
    
    # Generate Benchmark Weights (Cap Weighted)
    cap_vals = metadata['Cap'].values
    wb_static = cap_vals / np.sum(cap_vals)
    benchmark_weights = pd.Series(wb_static, index=assets)
    
    # 1. Screening in T1 (Independent Enhancement Logic)
    print("\n🔍 Phase 1: Screening for 'Dead' Alphas in T1 (Enhancement Strategy)...")
    engine_t1 = Alphas(t1_data)
    candidates = FAST_ALPHA
    
    dead_alphas = []
    
    # Reduce candidate list for demo speed if needed, but using FAST_ALPHA is standard
    for name in candidates:
        try:
            print(f"   Screening {name}...", end="\r")
            func = getattr(engine_t1, name)
            raw_alpha = func()
            # Z-score normalization
            raw_score = raw_alpha.sub(raw_alpha.mean(axis=1), axis=0).div(raw_alpha.std(axis=1), axis=0)
            
            rets, bmk = enhancement_backtest_run_strategy(name, raw_score, t1_data['returns'], metadata, benchmark_weights)
            m = calculate_enhancement_metrics(rets, bmk)
            
            if m:
                # Dead Criteria for Enhancement:
                # IR < 0.2 OR Annual Excess < 1%
                is_dead = (m['IR'] < 0.2) or (m['AnnExcess'] < 0.01)
                if is_dead:
                    dead_alphas.append(name)
        except Exception as e:
            # print(f"Error {name}: {e}")
            pass
            
    print(f"\n💀 Identified {len(dead_alphas)} Dead Alphas (Enhancement Logic): {dead_alphas}")
    
    # LIMIT FOR DEMO SPEED: Only process first 2
    # if len(dead_alphas) > 2:
    #     print("⚠️ Limiting to first 2 dead alphas for speed (Demo Mode)...")
    #     dead_alphas = dead_alphas[:2]

    # 2. Resurrection in T2
    print("\n⚗️ Phase 2: Resurrecting in T2 (Enhancement Framework)...")
    engine_t2 = Alphas(t2_data)
    transforms = NonlinearTransforms.get_all_transforms()
    
    resurrection_details = []
    best_transforms_map = {}
    
    for alpha in dead_alphas:
        print(f"   Enhancing {alpha}...")
        
        # Pre (Linear)
        func = getattr(engine_t2, alpha)
        raw_alpha = func()
        raw_score = raw_alpha.sub(raw_alpha.mean(axis=1), axis=0).div(raw_alpha.std(axis=1), axis=0)
        
        pre_rets, bmk_rets = enhancement_backtest_run_strategy(alpha, raw_score, t2_data['returns'], metadata, benchmark_weights)
        m_pre = calculate_enhancement_metrics(pre_rets, bmk_rets)
        if not m_pre: continue
        
        best_ir = m_pre['IR'] # Baseline
        best_trans = None
        best_m = m_pre
        
        # Try Transforms
        for trans_name, trans_func in transforms.items():
            try:
                print(f"      Testing {trans_name}...", end="\r")
                trans_alpha = raw_alpha.apply(trans_func, axis=0)
                trans_score = trans_alpha.sub(trans_alpha.mean(axis=1), axis=0).div(trans_alpha.std(axis=1), axis=0)
                
                post_rets, _ = enhancement_backtest_run_strategy(alpha + "_Post", trans_score, t2_data['returns'], metadata, benchmark_weights)
                m_post = calculate_enhancement_metrics(post_rets, bmk_rets)
                
                if m_post and m_post['IR'] > best_ir:
                    best_ir = m_post['IR']
                    best_trans = trans_name
                    best_m = m_post
            except:
                continue
        print(" " * 40, end="\r") # Clear line
                
        if best_trans:
            print(f"      ✅ Best: {best_trans} (IR: {m_pre['IR']:.2f} -> {best_m['IR']:.2f})")
            best_transforms_map[alpha] = best_trans
            resurrection_details.append({
                'Alpha': alpha.replace('_', r'\_'),
                'Transform': best_trans.replace('_', r'\_'),
                'Pre IR': m_pre['IR'], 'Post IR': best_m['IR'],
                'Pre Excess': m_pre['AnnExcess'], 'Post Excess': best_m['AnnExcess'],
                'Pre TE': m_pre['TE'], 'Post TE': best_m['TE']
            })
        else:
            print(f"      ❌ No improvement found.")
            
    # Save Results
    with open(os.path.join(ENHANCE_DIR, "dead_alphas_enhancement.json"), "w") as f:
        json.dump({'dead_alphas': dead_alphas, 'best_transforms': best_transforms_map}, f, indent=4)
        
    df = pd.DataFrame(resurrection_details)
    latex = df.to_latex(index=False, float_format="%.3f", escape=False)
    with open(os.path.join(ENHANCE_DIR, "enhancement_summary.tex"), 'w') as f:
        f.write(latex)
        
    print("✅ Enhanced Index Backtest Complete.")

if __name__ == "__main__":
    run_enhancement_backtest()
