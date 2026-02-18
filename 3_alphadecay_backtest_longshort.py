import pandas as pd
import numpy as np
import os
import sys
# import matplotlib.pyplot as plt
# import seaborn as sns
from scipy.stats import pearsonr, rankdata
# from sklearn.feature_selection import mutual_info_regression
from alpha101_lib import Alphas
from alpha_config import FAST_ALPHA
from MI import calc_mi_ensemble
import warnings
import qlib
from qlib.data import D

# Configuration
warnings.filterwarnings('ignore')
RESULT_DIR = os.path.join("result", "alpha_decay_longshort")
os.makedirs(RESULT_DIR, exist_ok=True)
SEED = 42
np.random.seed(SEED)

# Constants
GLOBAL_START = "2018-01-01"
GLOBAL_END = "2025-12-31"

# Rolling Window Parameters (Adjustable)
ROLLING_IS_MONTHS = 12   # In-Sample (IS) Training Period in months
ROLLING_OOS_MONTHS = 6   # Out-of-Sample (OOS) Testing Period in months
ROLLING_STEP_MONTHS = 1  # Rolling Step Size in months (Set = 1 for maximum overlapping samples)

def load_data(csv_path):
    print(f"📂 Loading data from Qlib (ignoring {csv_path})...")
    try:
        qlib.init(provider_uri='~/.qlib/qlib_data/cn_data')
    except:
        pass

    # Load Global Range
    # Note: Loading large range for CSI300 is fine.
    start_time = GLOBAL_START
    end_time = GLOBAL_END
    
    fields = ['$open', '$high', '$low', '$close', '$volume', '$amount', '$vwap']
    instruments = D.instruments(market='csi300')
    df = D.features(instruments, fields=fields, start_time=start_time, end_time=end_time)
    
    data_dict = {}
    mapping = {
        '$open': 'open', '$high': 'high', '$low': 'low', '$close': 'close',
        '$volume': 'volume', '$amount': 'amount', '$vwap': 'vwap'
    }
    
    for f, name in mapping.items():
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

def generate_rolling_windows(start_date_str, end_date_str, is_months=12, oos_months=3, step_months=3):
    """
    Generate rolling windows with configurable IS, OOS, and Step sizes.
    """
    start_dt = pd.Timestamp(start_date_str)
    end_dt = pd.Timestamp(end_date_str)
    
    windows = []
    current_start = start_dt
    
    while True:
        # Define IS period
        is_start = current_start
        is_end = is_start + pd.DateOffset(months=is_months) - pd.Timedelta(days=1)
        
        # Define OOS period (immediately following IS)
        oos_start = is_end + pd.Timedelta(days=1)
        oos_end = oos_start + pd.DateOffset(months=oos_months) - pd.Timedelta(days=1)
        
        # Check boundaries
        if oos_end > end_dt:
            break
            
        windows.append({
            'is_start': is_start,
            'is_end': is_end,
            'oos_start': oos_start,
            'oos_end': oos_end
        })
        
        # Step forward
        current_start = current_start + pd.DateOffset(months=step_months)
        
    return windows

def calculate_base_metrics(alpha_df, fwd_ret):
    """Calculate basic metrics for screening (Sharpe, MI)"""
    x = alpha_df.stack()
    y = fwd_ret.stack()
    common = x.index.intersection(y.index)
    x = x.loc[common]
    y = y.loc[common]
    
    if len(x) < 100: return None
    
    # Clean infinities and NaNs specifically for MI
    valid_mask = np.isfinite(x) & np.isfinite(y)
    x = x[valid_mask]
    y = y[valid_mask]
    
    if len(x) < 100: return None

    ranks = alpha_df.rank(axis=1, pct=True)
    long_mask = (ranks >= 0.8)
    short_mask = (ranks <= 0.2)
    
    long_rets = fwd_ret[long_mask].mean(axis=1)
    short_rets = fwd_ret[short_mask].mean(axis=1)
    ls_rets = (long_rets - short_rets).fillna(0)
    
    ann_ret = ls_rets.mean() * 252
    ann_vol = ls_rets.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    
    # 2. MI (Sampled) - Improved with Ensemble Rank Transform
    mi = calc_mi_ensemble(x.values, y.values, seed=SEED)
    
    return {
        'Sharpe': sharpe,
        'MI': mi
    }

def calculate_decay_curve(alpha_df, close_prices, max_lag=10):
    """Calculate IC decay from Lag 1 to Lag 10"""
    ic_curve = []
    daily_rets = close_prices.pct_change()
    
    for k in range(1, max_lag + 1):
        fwd_ret_k = daily_rets.shift(-k)
        
        x = alpha_df.stack()
        y = fwd_ret_k.stack()
        common = x.index.intersection(y.index)
        
        if len(common) > 100:
            corr, _ = pearsonr(x.loc[common], y.loc[common])
            ic_curve.append(corr)
        else:
            ic_curve.append(np.nan)
            
    return ic_curve

def run_experiment():
    print("🧪 Starting Information Persistence Test (Rolling Alpha Decay Analysis)...")
    
    # 1. Load Data
    full_data = load_data("alpha101_data.csv")
    engine = Alphas(full_data)
    
    # 2. Generate Windows
    windows = generate_rolling_windows(
        GLOBAL_START, 
        GLOBAL_END, 
        is_months=ROLLING_IS_MONTHS, 
        oos_months=ROLLING_OOS_MONTHS,
        step_months=ROLLING_STEP_MONTHS
    )
    print(f"\n📅 Generated {len(windows)} Rolling Windows (IS={ROLLING_IS_MONTHS}M, OOS={ROLLING_OOS_MONTHS}M, Step={ROLLING_STEP_MONTHS}M):")
    for i, w in enumerate(windows):
        print(f"   Window {i+1}: IS [{w['is_start'].date()} ~ {w['is_end'].date()}] -> OOS [{w['oos_start'].date()} ~ {w['oos_end'].date()}]")
        
    all_decay_data = []
    ic_decay_data = []
    
    # Optimization: Pre-compute all alphas on FULL data
    print("\n⚡ Pre-computing all alphas on global data to speed up rolling...")
    alpha_cache = {}
    valid_alpha_names = []
    
    for name in FAST_ALPHA:
        try:
            func = getattr(engine, name)
            df = func()
            alpha_cache[name] = df
            valid_alpha_names.append(name)
        except Exception:
            pass
            
    print(f"✅ Cached {len(valid_alpha_names)} alphas.")
    
    # Now Loop Windows
    for i, w in enumerate(windows):
        print(f"   Analyzing Window {i+1}...")
        
        # 3.1 IS Screening
        results_t1 = []
        is_mask = (full_data['returns'].index >= w['is_start']) & (full_data['returns'].index <= w['is_end'])
        oos_mask = (full_data['returns'].index >= w['oos_start']) & (full_data['returns'].index <= w['oos_end'])
        
        is_fwd_ret = full_data['fwd_returns'].loc[is_mask]
        oos_fwd_ret = full_data['fwd_returns'].loc[oos_mask]
        oos_close = full_data['close'].loc[oos_mask] # For IC decay
        
        if len(is_fwd_ret) < 200 or len(oos_fwd_ret) < 50:
             continue

        for name in valid_alpha_names:
            try:
                # Slice IS
                df_is = alpha_cache[name].loc[is_mask]
                m_t1 = calculate_base_metrics(df_is, is_fwd_ret)
                if m_t1:
                    results_t1.append({
                        'Alpha': name,
                        'Sharpe_IS': m_t1['Sharpe'],
                        'MI_IS': m_t1['MI']
                    })
            except Exception:
                pass
        
        df_results = pd.DataFrame(results_t1)
        if df_results.empty: continue
        
        # 3.2 Grouping (Dynamic per window)
        sharpe_threshold = 0.5
        valid_alphas = df_results[df_results['Sharpe_IS'] > sharpe_threshold].copy()
        
        if len(valid_alphas) < 5:
             # Fallback
             sharpe_threshold = df_results['Sharpe_IS'].median()
             valid_alphas = df_results[df_results['Sharpe_IS'] > sharpe_threshold].copy()
        
        if len(valid_alphas) < 2: continue

        mi_high_thresh = valid_alphas['MI_IS'].quantile(0.8)
        mi_low_thresh = valid_alphas['MI_IS'].quantile(0.2)
        
        group_high_mi = valid_alphas[valid_alphas['MI_IS'] >= mi_high_thresh]
        group_low_mi = valid_alphas[valid_alphas['MI_IS'] <= mi_low_thresh]
        
        # 3.3 OOS Analysis
        # Group A
        for _, row in group_high_mi.iterrows():
            name = row['Alpha']
            df_oos = alpha_cache[name].loc[oos_mask]
            
            # OOS Perf
            m_t2 = calculate_base_metrics(df_oos, oos_fwd_ret)
            if m_t2:
                sharpe_is = row['Sharpe_IS']
                if abs(sharpe_is) < 1e-6:
                    decay_ratio = np.nan # Avoid division by zero
                else:
                    decay_ratio = 1 - (m_t2['Sharpe'] / sharpe_is)
                    
                if not np.isnan(decay_ratio):
                    all_decay_data.append({
                        'Window': i+1,
                        'Group': 'High MI',
                        'Alpha': name,
                        'Sharpe_IS': sharpe_is,
                        'Sharpe_OOS': m_t2['Sharpe'],
                        'Decay_Ratio': decay_ratio,
                        'OOS_Start': w['oos_start']
                    })
            
            # Horizon Decay
            curve = calculate_decay_curve(df_oos, oos_close)
            for lag_idx, ic_val in enumerate(curve):
                ic_decay_data.append({
                    'Window': i+1,
                    'Group': 'High MI',
                    'Alpha': name,
                    'Lag': lag_idx + 1,
                    'IC': ic_val
                })
            
        # Group B
        for _, row in group_low_mi.iterrows():
            name = row['Alpha']
            df_oos = alpha_cache[name].loc[oos_mask]
            
            # OOS Perf
            m_t2 = calculate_base_metrics(df_oos, oos_fwd_ret)
            if m_t2:
                sharpe_is = row['Sharpe_IS']
                if abs(sharpe_is) < 1e-6:
                    decay_ratio = np.nan
                else:
                    decay_ratio = 1 - (m_t2['Sharpe'] / sharpe_is)
                
                if not np.isnan(decay_ratio):
                    all_decay_data.append({
                        'Window': i+1,
                        'Group': 'Low MI',
                        'Alpha': name,
                        'Sharpe_IS': sharpe_is,
                        'Sharpe_OOS': m_t2['Sharpe'],
                        'Decay_Ratio': decay_ratio,
                        'OOS_Start': w['oos_start']
                    })
                
            # Horizon Decay
            curve = calculate_decay_curve(df_oos, oos_close)
            for lag_idx, ic_val in enumerate(curve):
                ic_decay_data.append({
                    'Window': i+1,
                    'Group': 'Low MI',
                    'Alpha': name,
                    'Lag': lag_idx + 1,
                    'IC': ic_val
                })

    # 5. Save Data Only
    print("\n💾 Saving raw data for reporting...")
    
    if not all_decay_data:
        print("❌ No decay data collected.")
        return

    # Save Decay Data
    df_decay = pd.DataFrame(all_decay_data)
    df_decay.to_csv(os.path.join(RESULT_DIR, 'decay_raw_data.csv'), index=False)
    print(f"   - Saved {len(df_decay)} rows to decay_raw_data.csv")
    
    # Save IC Decay Data
    if ic_decay_data:
        df_ic = pd.DataFrame(ic_decay_data)
        df_ic.to_csv(os.path.join(RESULT_DIR, 'ic_decay_raw_data.csv'), index=False)
        print(f"   - Saved {len(df_ic)} rows to ic_decay_raw_data.csv")
    
    print(f"\n✅ Data generation complete. Please run 4_alphadecay_report.py for analysis.")

if __name__ == "__main__":
    run_experiment()
