import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, rankdata
from sklearn.feature_selection import mutual_info_regression
from alpha101_lib import Alphas
from alpha_config import FAST_ALPHA
from MI import calc_mi_ensemble
import warnings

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
    print(f"📂 Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Filter by global range immediately to save memory
    df = df[(df['Date'] >= GLOBAL_START) & (df['Date'] <= GLOBAL_END)]
    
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

    # 1. Sharpe (Long Top 20% - Short Bottom 20%)
    # Note: Sharpe logic needs original ranks, which might be affected if we drop too many.
    # But for MI, we need clean data.
    # Let's separate the data used for MI vs Sharpe if needed.
    # Actually, calculate_base_metrics is called on alpha_df and fwd_ret.
    # If alpha_df has infs, rank might handle it (inf is high rank), but MI will fail.
    
    # Let's clean alpha_df for Sharpe too or just handle it?
    # Ranks handles infs fine usually.
    # But for consistency, let's just use the cleaned 1D arrays for MI, 
    # and use the original DF for Sharpe (handling NaNs implicitly in mean()).
    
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
    # Use Rank MI (Copula Entropy) with Ensemble k-NN to be robust against outliers and hyperparameter choice
    mi = calc_mi_ensemble(x.values, y.values, seed=SEED)
    
    return {
        'Sharpe': sharpe,
        'MI': mi
    }

def calculate_decay_curve(alpha_df, close_prices, max_lag=10):
    """Calculate IC decay from Lag 1 to Lag 10"""
    ic_curve = []
    daily_rets = close_prices.pct_change()
    
    # Standardize alpha once (cross-sectional z-score) for IC calculation
    # Note: Pearson correlation is invariant to linear scale, but handling NaNs is important
    
    for k in range(1, max_lag + 1):
        # Return at T+k: (P_{t+k} - P_{t+k-1}) / P_{t+k-1}
        # We align Alpha_t with Return_{t+k}
        # In our data_dict, 'returns' is (P_t - P_{t-1})/P_{t-1}
        # So 'returns' shifted by -k is Return_{t+k} relative to aligned index t
        
        # Wait, let's be precise:
        # data_dict['fwd_returns'] is shift(-1) of pct_change(). 
        # i.e. at index t, it holds (P_{t+1} - P_t)/P_t. This is Lag 1 return.
        
        # We want Lag k return: (P_{t+k} - P_{t+k-1})/P_{t+k-1}
        # This corresponds to pct_change().shift(-k)
        
        fwd_ret_k = daily_rets.shift(-k)
        
        # Calculate IC
        # Stack to 1D arrays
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
    
    # 3. Rolling Analysis
    for i, w in enumerate(windows):
        print(f"\n🔄 Processing Window {i+1}/{len(windows)}...")
        
        # Get Data Slices
        t1_data = get_period_data(full_data, w['is_start'], w['is_end'])
        t2_data = get_period_data(full_data, w['oos_start'], w['oos_end'])
        
        # Check if data is sufficient (at least 200 trading days for IS, 50 for OOS)
        if len(t1_data['close']) < 200 or len(t2_data['close']) < 50:
            print(f"⚠️ Skipping Window {i+1} due to insufficient trading days.")
            continue
            
        # Initialize engines for sliced data? 
        # Actually Alphas engine computes on full data usually, but here we need correct lookback.
        # Ideally, we should compute alpha on full data, then slice.
        # But for 'screening', we must only see IS data.
        # Our Alphas library uses `self.data`. We can re-instantiate it.
        # Optimization: Pre-compute all alphas on FULL data once, then slice?
        # Yes, that's much faster.
        # However, some alphas might use expanding windows? 
        # Assuming standard alphas are time-invariant formulas.
        
        # Let's compute all alphas on full data first to save massive time
        # BUT wait, we need to respect the "Training" concept.
        # Screening is based on IS performance.
        # So we just need the alpha values in IS and OOS.
        # If we compute on full data, we are fine as long as we don't peek forward in formula (standard alphas don't).
        pass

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
