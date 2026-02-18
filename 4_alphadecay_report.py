import pandas as pd
import numpy as np
import os
import statsmodels.api as sm
from scipy import stats

# Configuration
DATA_DIR = os.path.join("result", "alpha_decay_longshort")
# Script 4 saves its results back to the same directory for Script 5 to pick up
RESULT_DIR = DATA_DIR 

def save_table_data(df, name):
    """Save DataFrame to CSV for Script 5 and TeX for Paper"""
    # 1. Save CSV (Keep original behavior)
    path = os.path.join(RESULT_DIR, f"{name}.csv")
    df.to_csv(path)
    print(f"💾 Saved {name}.csv to {RESULT_DIR}")

    # 2. Save TeX
    TEX_TAB_DIR = os.path.join("tex", "tab")
    os.makedirs(TEX_TAB_DIR, exist_ok=True)
    tex_path = os.path.join(TEX_TAB_DIR, f"4_{name}.tex")
    
    # Simple TeX export
    try:
        # No caption/label to avoid table wrapper
        df.to_latex(tex_path, float_format="%.4f")
        print(f"💾 Saved TeX table to {tex_path}")
    except Exception as e:
        print(f"⚠️ Failed to save TeX for {name}: {e}")

def load_data():
    print("📂 Loading data...")
    decay_path = os.path.join(DATA_DIR, "decay_raw_data.csv")
    ic_path = os.path.join(DATA_DIR, "ic_decay_raw_data.csv")
    
    if not os.path.exists(decay_path):
        print(f"❌ File not found: {decay_path}")
        return pd.DataFrame(), pd.DataFrame()
        
    df_decay = pd.read_csv(decay_path)
    if os.path.exists(ic_path):
        df_ic = pd.read_csv(ic_path)
    else:
        df_ic = pd.DataFrame()
    
    # Parse dates
    df_decay['OOS_Start'] = pd.to_datetime(df_decay['OOS_Start'])
    
    # Clean data
    df_decay.dropna(subset=['Decay_Ratio', 'Sharpe_IS', 'Sharpe_OOS'], inplace=True)
    
    return df_decay, df_ic

def descriptive_stats(df):
    print("\n📊 Calculating Descriptive Statistics...")
    stats_cols = ['Sharpe_IS', 'Sharpe_OOS', 'Decay_Ratio']
    
    simple_stats = []
    for group in df['Group'].unique():
        sub = df[df['Group'] == group]
        for col in stats_cols:
            s = sub[col]
            simple_stats.append({
                'Group': group,
                'Metric': col,
                'Mean': s.mean(),
                'Std': s.std(),
                'Median': s.median(),
                'Skew': s.skew(),
                'Kurt': s.kurt()
            })
            
    df_stats = pd.DataFrame(simple_stats).set_index(['Group', 'Metric'])
    save_table_data(df_stats, "descriptive_stats")

def correlation_analysis(df):
    print("\n🔗 Calculating Correlation Matrix...")
    cols = ['Sharpe_IS', 'Sharpe_OOS', 'Decay_Ratio']
    
    corr_p = df[cols].corr(method='pearson')
    corr_s = df[cols].corr(method='spearman')
    
    # Combine: Upper triangle Pearson, Lower triangle Spearman
    combined = corr_p.copy()
    for i in range(len(cols)):
        for j in range(i):
            combined.iloc[i, j] = corr_s.iloc[i, j]
            
    save_table_data(combined, "correlation_matrix")

def regression_analysis(df):
    print("\nwv Calculating Regression Analysis (Fama-MacBeth)...")
    
    # Fama-MacBeth: Cross-sectional regression per window, then average coefficients
    windows = df['Window'].unique()
    coeffs = []
    
    for w in windows:
        sub = df[df['Window'] == w]
        if len(sub) < 5: continue
        
        # Model: Decay_Ratio ~ Sharpe_IS
        y = sub['Decay_Ratio']
        X = sm.add_constant(sub[['Sharpe_IS']])
        
        try:
            model = sm.OLS(y, X).fit()
            coeffs.append(model.params)
        except:
            pass
            
    df_coeffs = pd.DataFrame(coeffs)
    
    # T-test on means
    results = []
    for col in df_coeffs.columns:
        mean_beta = df_coeffs[col].mean()
        std_beta = df_coeffs[col].std()
        n = len(df_coeffs)
        if n > 1:
            t_stat = mean_beta / (std_beta / np.sqrt(n)) if std_beta > 0 else 0
            p_val = 2 * (1 - stats.t.cdf(abs(t_stat), n-1))
        else:
            t_stat = np.nan
            p_val = np.nan
        
        results.append({
            'Factor': col,
            'Coeff': mean_beta,
            't-stat': t_stat,
            'p-value': p_val
        })
        
    df_res = pd.DataFrame(results).set_index('Factor')
    save_table_data(df_res, "fama_macbeth_reg")

def robust_tests(df):
    print("\n🛡️ Calculating Robustness Tests...")
    # Split by Time Period (Pre-2022 vs Post-2022)
    df['Period'] = np.where(df['OOS_Start'] < '2022-01-01', 'Pre-2022', 'Post-2022')
    
    summary = df.groupby(['Group', 'Period'])['Decay_Ratio'].mean().unstack()
    save_table_data(summary, "robustness_subsample")

def generate_diff_test_table(df):
    print("\n⚖️ Calculating Statistical Difference Tests...")
    
    # Define metrics to test
    metrics = {
        'Sharpe IS': 'Sharpe_IS',
        'Sharpe OOS': 'Sharpe_OOS',
        'Decay Ratio': 'Decay_Ratio'
    }
    
    # Separate groups
    group_high = df[df['Group'] == 'High MI']
    group_low = df[df['Group'] == 'Low MI']
    
    results = []
    
    for label, col in metrics.items():
        # Data
        x = group_high[col].dropna()
        y = group_low[col].dropna()
        
        if len(x) == 0 or len(y) == 0:
            continue
            
        # Means
        mean_high = x.mean()
        mean_low = y.mean()
        diff = mean_high - mean_low
        
        # Newey-West HAC Adjustment
        ts_high = group_high.groupby('Window')[col].mean()
        ts_low = group_low.groupby('Window')[col].mean()
        
        # Align windows
        common_windows = ts_high.index.intersection(ts_low.index)
        ts_diff = ts_high.loc[common_windows] - ts_low.loc[common_windows]
        
        t_stat = np.nan
        p_val_t = np.nan
        
        if len(ts_diff) > 2:
            try:
                # Newey-West T-test on the time series of differences
                model = sm.OLS(ts_diff, np.ones(len(ts_diff))).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
                t_stat = model.tvalues[0]
                p_val_t = model.pvalues[0]
            except:
                t_stat, p_val_t = stats.ttest_ind(x, y, equal_var=False)
        else:
            # Fallback if too few windows
            t_stat, p_val_t = stats.ttest_ind(x, y, equal_var=False)

        # KS-test
        ks_stat, p_val_ks = stats.ks_2samp(x, y)
        
        results.append({
            'Metric': label,
            'High MI Mean': mean_high,
            'Low MI Mean': mean_low,
            'Diff': diff,
            't-stat (NW)': t_stat,
            'p-val (t)': p_val_t,
            'KS-stat': ks_stat,
            'p-val (KS)': p_val_ks
        })
        
    df_res = pd.DataFrame(results).set_index('Metric')
    save_table_data(df_res, "diff_test_table")

def main():
    df_decay, df_ic = load_data()
    
    if df_decay.empty:
        print("❌ No data found.")
        return

    # Calculate and Save Stats
    descriptive_stats(df_decay)
    correlation_analysis(df_decay)
    regression_analysis(df_decay)
    robust_tests(df_decay)
    generate_diff_test_table(df_decay)
    
    print("\n✅ Statistical analysis complete. Data saved for visualization.")

if __name__ == "__main__":
    main()
