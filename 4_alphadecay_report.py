import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

# Configuration
DATA_DIR = os.path.join("result", "alpha_decay_longshort")
FIG_DIR = os.path.join("tex", "fig")
TAB_DIR = os.path.join("tex", "tab")

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

# Set Academic Plotting Style
plt.style.use('seaborn-v0_8-paper')
plt.rcParams.update({
    "font.family": "serif",
    "axes.labelsize": 10,
    "font.size": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.figsize": (8, 5),
    "savefig.dpi": 300
})

def save_plot(name):
    """Save plot in PDF and EPS formats"""
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"{name}.pdf"))
    plt.savefig(os.path.join(FIG_DIR, f"{name}.eps"))
    plt.close()
    print(f"   - Saved plot: {name}")

def save_latex_table(df, name, caption=None, label=None):
    """Save DataFrame as LaTeX table (tabular only)"""
    # Replace underscores with spaces in index and columns to avoid LaTeX issues
    if isinstance(df.index, pd.MultiIndex):
        df.index = df.index.set_levels([
            idx.astype(str).str.replace('_', ' ') for idx in df.index.levels
        ])
    else:
        df.index = df.index.astype(str).str.replace('_', ' ')
        
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.set_levels([
            col.astype(str).str.replace('_', ' ') for col in df.columns.levels
        ])
    else:
        df.columns = df.columns.astype(str).str.replace('_', ' ')
    
    latex = df.to_latex(
        index=True,
        float_format="%.3f",
        caption=None, # Disable caption to avoid table environment
        label=None,   # Disable label to avoid table environment
        position=None,
        column_format="l" + "c" * len(df.columns),
        escape=True   # Let pandas handle other escaping
    )
    
    path = os.path.join(TAB_DIR, f"{name}.tex")
    with open(path, "w") as f:
        f.write(latex)
    print(f"   - Saved table: {name}")

def bootstrap_ci(data, n_boot=1000, ci=95):
    """Calculate Bootstrap CI"""
    means = [np.mean(np.random.choice(data, size=len(data), replace=True)) for _ in range(n_boot)]
    lower = np.percentile(means, (100-ci)/2)
    upper = np.percentile(means, 100 - (100-ci)/2)
    return lower, upper

def load_data():
    print("📂 Loading data...")
    df_decay = pd.read_csv(os.path.join(DATA_DIR, "decay_raw_data.csv"))
    df_ic = pd.read_csv(os.path.join(DATA_DIR, "ic_decay_raw_data.csv"))
    
    # Parse dates
    df_decay['OOS_Start'] = pd.to_datetime(df_decay['OOS_Start'])
    
    # Clean data
    df_decay.dropna(subset=['Decay_Ratio', 'Sharpe_IS', 'Sharpe_OOS'], inplace=True)
    
    return df_decay, df_ic

def descriptive_stats(df):
    print("\n📊 Generating Descriptive Statistics...")
    stats_cols = ['Sharpe_IS', 'Sharpe_OOS', 'Decay_Ratio']
    
    # Grouped stats
    desc = df.groupby('Group')[stats_cols].describe().T
    
    # Filter useful stats
    desc = desc.loc[(slice(None), ['mean', 'std', '50%', 'min', 'max']), :]
    desc.index.names = ['Metric', 'Stat']
    
    # Add Skew/Kurt
    skew = df.groupby('Group')[stats_cols].skew().T
    kurt = df.groupby('Group')[stats_cols].apply(pd.DataFrame.kurt).T
    
    # This structure is complex for direct LaTeX, let's simplify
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
    save_latex_table(df_stats, "descriptive_stats", "Descriptive Statistics of Alpha Decay", "tab:desc_stats")

def correlation_analysis(df):
    print("\n🔗 Generating Correlation Analysis...")
    cols = ['Sharpe_IS', 'Sharpe_OOS', 'Decay_Ratio']
    
    corr_p = df[cols].corr(method='pearson')
    corr_s = df[cols].corr(method='spearman')
    
    # Combine: Upper triangle Pearson, Lower triangle Spearman
    combined = corr_p.copy()
    for i in range(len(cols)):
        for j in range(i):
            combined.iloc[i, j] = corr_s.iloc[i, j]
            
    save_latex_table(combined, "correlation_matrix", "Pearson (Upper) and Spearman (Lower) Correlations", "tab:corr_matrix")

def regression_analysis(df):
    print("\nwv Generating Regression Analysis (Fama-MacBeth)...")
    
    # Fama-MacBeth: Cross-sectional regression per window, then average coefficients
    windows = df['Window'].unique()
    coeffs = []
    
    for w in windows:
        sub = df[df['Window'] == w]
        if len(sub) < 5: continue
        
        # Model: Decay_Ratio ~ Sharpe_IS (Is high Sharpe more prone to decay?)
        # Standardize inputs for comparability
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
        t_stat = mean_beta / (std_beta / np.sqrt(n))
        p_val = 2 * (1 - stats.t.cdf(abs(t_stat), n-1))
        
        stars = "***" if p_val < 0.01 else "**" if p_val < 0.05 else "*" if p_val < 0.1 else ""
        
        results.append({
            'Factor': col,
            'Coeff': f"{mean_beta:.4f}{stars}",
            't-stat': t_stat,
            'p-value': p_val
        })
        
    df_res = pd.DataFrame(results).set_index('Factor')
    save_latex_table(df_res, "fama_macbeth_reg", "Fama-MacBeth Regression: Determinants of Decay Ratio", "tab:fm_reg")

def robust_tests(df):
    print("\n🛡️ Performing Robustness Tests...")
    # Split by Time Period (Pre-2022 vs Post-2022)
    df['Period'] = np.where(df['OOS_Start'] < '2022-01-01', 'Pre-2022', 'Post-2022')
    
    summary = df.groupby(['Group', 'Period'])['Decay_Ratio'].mean().unstack()
    save_latex_table(summary, "robustness_subsample", "Sub-sample Robustness Test: Decay Ratio by Period", "tab:robustness")

def plot_alpha_decay_ts(df):
    print("\n📈 Plotting Alpha Decay Time Series...")
    plt.figure(figsize=(10, 6))
    
    # Aggregate by date and group
    agg = df.groupby(['OOS_Start', 'Group'])['Decay_Ratio'].agg(['mean', 'sem']).reset_index()
    agg['ci_lower'] = agg['mean'] - 1.96 * agg['sem']
    agg['ci_upper'] = agg['mean'] + 1.96 * agg['sem']
    
    groups = agg['Group'].unique()
    colors = {'High MI': 'red', 'Low MI': 'blue'}
    
    for g in groups:
        sub = agg[agg['Group'] == g]
        plt.plot(sub['OOS_Start'], sub['mean'], label=g, color=colors.get(g, 'black'), marker='o', markersize=4)
        plt.fill_between(sub['OOS_Start'], sub['ci_lower'], sub['ci_upper'], color=colors.get(g, 'black'), alpha=0.2)
        
    plt.title('Rolling Alpha Decay Ratio with 95% Confidence Intervals')
    plt.xlabel('OOS Start Date')
    plt.ylabel('Decay Ratio (1 - OOS/IS)')
    plt.axhline(0, color='gray', linestyle='--')
    plt.legend()
    plt.grid(True, alpha=0.3)
    save_plot("alpha_decay_ts_ci")

def plot_horizon_decay(df_ic):
    print("\n📈 Plotting Horizon Decay Curve...")
    plt.figure(figsize=(8, 6))
    
    sns.lineplot(
        data=df_ic, 
        x='Lag', 
        y='IC', 
        hue='Group', 
        palette={'High MI': 'red', 'Low MI': 'blue'},
        err_style='band', # Draws CI
        marker='o'
    )
    
    plt.title('Alpha Horizon Decay: IC vs Lag Days')
    plt.xlabel('Lag Days')
    plt.ylabel('Information Coefficient (IC)')
    plt.grid(True, alpha=0.3)
    save_plot("horizon_decay_curve_ci")

def plot_boxplots(df):
    print("\n📈 Plotting Distribution Boxplots...")
    plt.figure(figsize=(6, 6))
    sns.boxplot(x='Group', y='Sharpe_OOS', data=df, palette={'High MI': 'red', 'Low MI': 'blue'}, width=0.5)
    plt.title('Distribution of OOS Sharpe Ratios')
    plt.ylabel('Annualized Sharpe Ratio')
    plt.grid(True, axis='y', alpha=0.3)
    save_plot("oos_sharpe_boxplot")

def plot_heatmap(df):
    print("\n📈 Plotting Alpha Performance Heatmap...")
    # Pivot: Index=Window, Columns=Alpha (Top 20 most frequent alphas), Values=Decay_Ratio
    top_alphas = df['Alpha'].value_counts().head(20).index
    sub = df[df['Alpha'].isin(top_alphas)]
    
    pivot = sub.pivot_table(index='Alpha', columns='Window', values='Decay_Ratio')
    
    plt.figure(figsize=(12, 8))
    sns.heatmap(pivot, cmap='RdYlGn_r', center=0, annot=False, cbar_kws={'label': 'Decay Ratio'})
    plt.title('Heatmap of Alpha Decay Ratio across Rolling Windows')
    plt.tight_layout()
    save_plot("alpha_decay_heatmap")

def generate_diff_test_table(df):
    print("\n⚖️ Generating Statistical Difference Test Table...")
    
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
        
        # Means
        mean_high = x.mean()
        mean_low = y.mean()
        diff = mean_high - mean_low
        
        # Newey-West HAC Adjustment for Overlapping Data
        # Lag = OOS months - 1 (Standard practice)
        # Assuming monthly data, but our data is 1 row per window per factor.
        # The overlap depends on rolling step vs OOS length.
        # Overlap ratio = (OOS - Step) / Step = (6-1)/1 = 5.
        # We should use Newey-West correction on the difference of means.
        
        # Method: Regress (High - Low) on Constant with HAC standard errors?
        # But we have panel data (multiple alphas per window).
        # Simplified robust approach: 
        # 1. Calculate average metric per window for each group -> Time Series
        # 2. Perform t-test on the Time Series of (Mean_High_t - Mean_Low_t) with HAC.
        
        # Aggregate by Window first to handle cross-sectional correlation
        ts_high = group_high.groupby('Window')[col].mean()
        ts_low = group_low.groupby('Window')[col].mean()
        
        # Align windows
        common_windows = ts_high.index.intersection(ts_low.index)
        ts_diff = ts_high.loc[common_windows] - ts_low.loc[common_windows]
        
        if len(ts_diff) > 2:
            # Newey-West T-test on the time series of differences
            # Lags = int(6 - 1) = 5 (since OOS=6)
            model = sm.OLS(ts_diff, np.ones(len(ts_diff))).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
            t_stat = model.tvalues[0]
            p_val_t = model.pvalues[0]
        else:
            # Fallback if too few windows
            t_stat, p_val_t = stats.ttest_ind(x, y, equal_var=False)

        # KS-test (Non-parametric distribution difference)
        # KS is sensitive to sample size, use original pooled data
        ks_stat, p_val_ks = stats.ks_2samp(x, y)
        
        # Format results
        stars_t = "***" if p_val_t < 0.01 else "**" if p_val_t < 0.05 else "*" if p_val_t < 0.1 else ""
        stars_ks = "***" if p_val_ks < 0.01 else "**" if p_val_ks < 0.05 else "*" if p_val_ks < 0.1 else ""
        
        results.append({
            'Metric': label,
            'High MI Mean': f"{mean_high:.4f}",
            'Low MI Mean': f"{mean_low:.4f}",
            'Diff': f"{diff:.4f}",
            't-stat (NW)': f"{t_stat:.4f}{stars_t}",
            'KS-stat': f"{ks_stat:.4f}{stars_ks}"
        })
        
    df_res = pd.DataFrame(results).set_index('Metric')
    save_latex_table(df_res, "diff_test_table", "Statistical Difference Tests: High MI vs Low MI (Newey-West Adj.)", "tab:diff_tests")

def main():
    df_decay, df_ic = load_data()
    
    if df_decay.empty:
        print("❌ No data found.")
        return

    # 1. Tables
    descriptive_stats(df_decay)
    correlation_analysis(df_decay)
    regression_analysis(df_decay)
    robust_tests(df_decay)
    generate_diff_test_table(df_decay) # Replaces scatter plot logic with table generation
    
    # 2. Plots
    plot_alpha_decay_ts(df_decay)
    plot_horizon_decay(df_ic)
    plot_boxplots(df_decay)
    plot_heatmap(df_decay)
    # plot_scatter_significance(df_decay) # Removed as requested
    
    print("\n✅ All reports generated successfully.")

if __name__ == "__main__":
    main()
