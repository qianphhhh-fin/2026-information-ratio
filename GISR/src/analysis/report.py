import pandas as pd
import numpy as np
from scipy.stats import spearmanr

def calculate_correlations(df):
    metrics = [c for c in df.columns if c not in ['id', 'type', 'Oracle']]
    
    # 1. Overall Correlation
    overall_corr = {}
    for m in metrics:
        s1 = df['Oracle'].fillna(0)
        s2 = df[m].fillna(0)
        # Avoid constant input error
        if np.std(s1) == 0 or np.std(s2) == 0:
            corr = 0.0
        else:
            corr, _ = spearmanr(s1, s2)
        overall_corr[m] = corr
        
    # 2. Subset Stats
    subset_stats = {}
    types = df['type'].unique()
    
    for t in types:
        sub_df = df[df['type'] == t]
        stats_row = {}
        for m in metrics:
            # Mean score
            stats_row[m] = sub_df[m].mean()
        subset_stats[t] = stats_row
        
    return overall_corr, subset_stats

def print_report(df):
    overall, subsets = calculate_correlations(df)
    
    print("\n" + "="*110)
    print("GISR VALIDATION RESULTS")
    print("="*110)
    print(f"{'Metric':<12} | {'Rank Corr':<10} | {'Linear':<12} | {'NonLinear':<12} | {'Spurious':<12} | {'TailRisk':<12} | {'Regime':<12}")
    print(f"{'':<12} | {'(Overall)':<10} | {'(Mean Score)':<12} | {'(Mean Score)':<12} | {'(Mean Score)':<12} | {'(Mean Score)':<12} | {'(Mean Score)':<12}")
    print("-" * 110)
    
    # Sort metrics for display
    metric_order = ['SR_Naive', 'SR_Lo', 'PSR', 'DSR', 'IR_DS', 'GISR']
    
    for m in metric_order:
        if m not in overall: continue
        
        corr = overall[m]
        l_mean = subsets.get('Linear', {}).get(m, 0.0)
        nl_mean = subsets.get('NonLinear', {}).get(m, 0.0)
        s_mean = subsets.get('Spurious', {}).get(m, 0.0)
        t_mean = subsets.get('TailRisk', {}).get(m, 0.0)
        r_mean = subsets.get('RegimeShift', {}).get(m, 0.0)
        
        print(f"{m:<12} | {corr:10.4f} | {l_mean:12.4f} | {nl_mean:12.4f} | {s_mean:12.4f} | {t_mean:12.4f} | {r_mean:12.4f}")
        
    print("-" * 110)
    print("Legend:")
    print("Rank Corr: Overall Spearman Correlation with Oracle (Higher is Better).")
    print("Mean Score: Average Metric Value for each subset.")
    print("  - Linear: Should be High.")
    print("  - NonLinear: GISR should be High, others Low.")
    print("  - Spurious: Should be Low. (Naive SR often fails here).")
    print("  - TailRisk: Should be Low. (Naive SR often fails here).")
    print("="*110)
