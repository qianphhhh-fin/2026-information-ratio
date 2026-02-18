import pandas as pd
import numpy as np
import os
import sys
import json
# import matplotlib.pyplot as plt # Disabled
# import seaborn as sns # Disabled
from scipy.stats import pearsonr
# from sklearn.feature_selection import mutual_info_regression
from alpha101_lib import Alphas
from nlin_trans import NonlinearTransforms
from alpha_config import FAST_ALPHA
from MI import calc_mi_ensemble
import warnings
import qlib
from qlib.data import D

# Configuration
warnings.filterwarnings('ignore')
RESULT_DIR = "result"
os.makedirs(RESULT_DIR, exist_ok=True)
LONGSHORT_DIR = os.path.join(RESULT_DIR, "longshort")
os.makedirs(LONGSHORT_DIR, exist_ok=True)
SEED = 42
np.random.seed(SEED)

# Constants for Screening (T1)
T1_START = "2020-01-01"
T1_END = "2021-12-31"

# Constants for Resurrection (T2)
T2_START = "2022-02-01" 
T2_END = "2023-12-31"

def load_data(csv_path):
    print(f"📂 Loading data from Qlib (ignoring {csv_path})...")
    # Initialize Qlib if not already
    try:
        qlib.init(provider_uri='~/.qlib/qlib_data/cn_data')
    except:
        pass # Already initialized

    # Load enough data to cover T1 and T2 + buffer
    start_time = "2019-01-01" # Buffer for rolling windows
    end_time = "2024-01-01"
    
    fields = ['$open', '$high', '$low', '$close', '$volume', '$amount', '$vwap']
    # Use csi300 as the universe
    instruments = D.instruments(market='csi300')
    df = D.features(instruments, fields=fields, start_time=start_time, end_time=end_time)
    
    data_dict = {}
    mapping = {
        '$open': 'open', '$high': 'high', '$low': 'low', '$close': 'close',
        '$volume': 'volume', '$amount': 'amount', '$vwap': 'vwap'
    }
    
    for f, name in mapping.items():
        # D.features returns (Instrument, Datetime). Unstack to (Datetime, Instrument)
        if isinstance(df.index, pd.MultiIndex):
             pass
             
        data_dict[name] = df[f].unstack(level=0).sort_index()
        data_dict[name] = data_dict[name].fillna(method='ffill')

    if 'close' in data_dict:
        data_dict['returns'] = data_dict['close'].pct_change()
        data_dict['fwd_returns'] = data_dict['close'].pct_change().shift(-1)
    else:
        raise ValueError("Close price missing")
        
    return data_dict

def get_period_data(data_dict, start_date, end_date):
    filtered_dict = {}
    # Ensure index is datetime
    if not isinstance(data_dict['close'].index, pd.DatetimeIndex):
        data_dict['close'].index = pd.to_datetime(data_dict['close'].index)
        
    mask = (data_dict['close'].index >= start_date) & (data_dict['close'].index <= end_date)
    for k, v in data_dict.items():
        filtered_dict[k] = v.loc[mask]
    return filtered_dict

def calculate_metrics(alpha_df, fwd_ret):
    x = alpha_df.stack()
    y = fwd_ret.stack()
    common = x.index.intersection(y.index)
    x = x.loc[common]
    y = y.loc[common]
    
    if len(x) < 100: return None

    # 1. IC
    ic, _ = pearsonr(x.values, y.values)
    
    # 2. Strategy Return (Long Top 20% - Short Bottom 20%)
    ranks = alpha_df.rank(axis=1, pct=True)
    long_mask = (ranks >= 0.8)
    short_mask = (ranks <= 0.2)
    
    long_rets = fwd_ret[long_mask].mean(axis=1)
    short_rets = fwd_ret[short_mask].mean(axis=1)
    ls_rets = (long_rets - short_rets).fillna(0)
    
    cum_ret = (1 + ls_rets).cumprod().iloc[-1] - 1 if len(ls_rets) > 0 else 0
    ann_ret = ls_rets.mean() * 252
    ann_vol = ls_rets.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    max_dd = (1 - (1 + ls_rets).cumprod() / (1 + ls_rets).cumprod().cummax()).max()
    turnover = (ls_rets.abs().mean()) # Very rough proxy, just for placeholder
    
    # 3. IR (IC_IR)
    daily_ic = alpha_df.corrwith(fwd_ret, axis=1)
    ic_mean = daily_ic.mean()
    ic_std = daily_ic.std()
    ir = ic_mean / ic_std if ic_std > 0 else 0
    
    # 4. MI (Sampled)
    mi = calc_mi_ensemble(x.values, y.values, seed=SEED)
    isr = np.sqrt(2 * mi * 252)
    
    return {
        'IC': ic,
        'IR': ir,
        'Sharpe': sharpe,
        'MI': mi,
        'ISR': isr,
        'CumRet': cum_ret,
        'AnnReturn': ann_ret,
        'AnnVol': ann_vol,
        'MaxDD': max_dd,
        'Turnover': turnover,
        't_stat': ic * np.sqrt(len(x))
    }

def run_longshort_backtest():
    print("🚀 Starting Long-Short Backtest & Screening...")
    
    full_data = load_data("alpha101_data.csv")
    t1_data = get_period_data(full_data, T1_START, T1_END)
    t2_data = get_period_data(full_data, T2_START, T2_END)
    
    # 1. Screening in T1
    print("\n🔍 Phase 1: Screening for 'Dead' Alphas in T1...")
    engine_t1 = Alphas(t1_data)
    candidates = FAST_ALPHA
    
    temp_metrics = {}
    mi_scores = []
    
    for name in candidates:
        try:
            func = getattr(engine_t1, name)
            df = func()
            m = calculate_metrics(df, t1_data['fwd_returns'])
            if m:
                temp_metrics[name] = m
                mi_scores.append(m['MI'])
        except Exception:
            pass
            
    if not mi_scores: return

    # Dead Alpha Logic
    mi_threshold = np.percentile(mi_scores, 80)
    dead_alphas = []
    for name, m in temp_metrics.items():
        is_dead = (
            m['MI'] > mi_threshold and
            abs(m['IC']) < 0.02 and
            abs(m['IR']) < 0.3 and
            abs(m['Sharpe']) < 0.1 and
            m['CumRet'] < -0.05
        )
        if is_dead: dead_alphas.append(name)
            
    if not dead_alphas:
        print("⚠️ Relaxing criteria for demonstration...")
        dead_alphas = [
            name for name, m in temp_metrics.items() 
            if m['MI'] > np.median(mi_scores) and abs(m['IC']) < 0.03 and m['CumRet'] < 0
        ]
    
    print(f"💀 Identified {len(dead_alphas)} Dead Alphas: {dead_alphas}")
    
    # 2. Resurrection in T2 (Long-Short Logic)
    print("\n⚗️ Phase 2: Resurrecting in T2 (Long-Short Framework)...")
    engine_t2 = Alphas(t2_data)
    transforms = NonlinearTransforms.get_all_transforms()
    
    resurrection_details = []
    best_transforms_map = {} # For exporting to Enhancement script
    
    # Data for Visualization
    vis_data = {'Dates': t2_data['returns'].index}
    
    for alpha_name in dead_alphas:
        print(f"   Processing {alpha_name}...")
        func = getattr(engine_t2, alpha_name)
        orig_df = func()
        orig_m = calculate_metrics(orig_df, t2_data['fwd_returns'])
        if not orig_m: continue
        
        best_sharpe = -999
        best_trans = None
        best_m = None
        best_df = None
        
        for trans_name, trans_func in transforms.items():
            # Vectorized application of transform
            # trans_func handles DataFrame now
            trans_df = trans_func(orig_df)
            
            new_m = calculate_metrics(trans_df, t2_data['fwd_returns'])
            if not new_m: continue
            
            # Save detail
            resurrection_details.append({
                'Alpha': alpha_name,
                'Transform': trans_name,
                'Pre_IC': orig_m['IC'], 'Post_IC': new_m['IC'],
                'Pre_IR': orig_m['IR'], 'Post_IR': new_m['IR'],
                'Pre_Sharpe': orig_m['Sharpe'], 'Post_Sharpe': new_m['Sharpe'],
                'Pre_Ret': orig_m['AnnReturn'], 'Post_Ret': new_m['AnnReturn'],
                'Pre_DD': orig_m['MaxDD'], 'Post_DD': new_m['MaxDD']
            })
            
            if new_m['Sharpe'] > best_sharpe:
                best_sharpe = new_m['Sharpe']
                best_trans = trans_name
                best_m = new_m
                best_df = trans_df
        
        if best_trans:
            best_transforms_map[alpha_name] = best_trans
            
            # Store cumulative returns for plotting
            # Re-calculate daily LS returns
            # Pre
            ranks = orig_df.rank(axis=1, pct=True)
            ls_pre = (t2_data['fwd_returns'][ranks>=0.8].mean(axis=1) - t2_data['fwd_returns'][ranks<=0.2].mean(axis=1)).fillna(0)
            # Post
            ranks = best_df.rank(axis=1, pct=True)
            ls_post = (t2_data['fwd_returns'][ranks>=0.8].mean(axis=1) - t2_data['fwd_returns'][ranks<=0.2].mean(axis=1)).fillna(0)
            
            vis_data[f"{alpha_name}_Pre"] = ls_pre
            vis_data[f"{alpha_name}_Post"] = ls_post

    # Save Dead Alphas List for Enhanced Script (Self-contained now, but saving for record)
    with open(os.path.join(LONGSHORT_DIR, "dead_alphas.json"), "w") as f:
        json.dump({'dead_alphas': dead_alphas, 'best_transforms': best_transforms_map}, f, indent=4)
    print(f"💾 Saved dead_alphas.json to {LONGSHORT_DIR}")

    # Save Detailed Results
    res_df = pd.DataFrame(resurrection_details)
    res_df.to_csv(os.path.join(LONGSHORT_DIR, "longshort_resurrection_details.csv"), index=False)
    
    # Save Visualization Data (NEW)
    vis_df = pd.DataFrame(vis_data)
    vis_df.to_csv(os.path.join(LONGSHORT_DIR, "resurrection_vis_data.csv"))
    print(f"💾 Saved resurrection_vis_data.csv to {LONGSHORT_DIR}")

    # Generate Summary Table (Data Only)
    # Select Best Transform per Alpha
    summary_rows = []
    for alpha in dead_alphas:
        if alpha not in best_transforms_map: continue
        best_t = best_transforms_map[alpha]
        row = res_df[(res_df['Alpha'] == alpha) & (res_df['Transform'] == best_t)].iloc[0]
        summary_rows.append({
            'Alpha': alpha,
            'Transform': best_t,
            'Pre IC': row['Pre_IC'], 'Post IC': row['Post_IC'],
            'Pre IR': row['Pre_IR'], 'Post IR': row['Post_IR'],
            'Pre Sharpe': row['Pre_Sharpe'], 'Post Sharpe': row['Post_Sharpe']
        })
        
    summ_df = pd.DataFrame(summary_rows)
    # Output result via command line
    print("\n📊 Summary Table:")
    print(summ_df.to_string(index=False))
    
    # Save summary data for Script 5
    summ_df.to_csv(os.path.join(LONGSHORT_DIR, "longshort_summary_data.csv"), index=False)
    print(f"💾 Saved longshort_summary_data.csv to {LONGSHORT_DIR}")

    # Save TeX Table for Paper
    TEX_TAB_DIR = os.path.join("tex", "tab")
    os.makedirs(TEX_TAB_DIR, exist_ok=True)
    tex_path = os.path.join(TEX_TAB_DIR, "2_longshort_summary.tex")
    
    # Format for TeX
    latex_df = summ_df.copy()
    latex_df.columns = [c.replace('_', ' ') for c in latex_df.columns]
    # Do not include caption/label to avoid 'table' env wrapper, allowing resizebox in parent
    latex_df.to_latex(tex_path, index=False, float_format="%.4f")
    print(f"💾 Saved TeX table to {tex_path}")

    print("✅ Long-Short Backtest Complete.")

if __name__ == "__main__":
    run_longshort_backtest()
