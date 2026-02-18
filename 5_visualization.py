import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
RESULT_DIR = "result"
ALPHA_DECAY_DIR = os.path.join(RESULT_DIR, "alpha_decay_longshort")
LONGSHORT_DIR = os.path.join(RESULT_DIR, "longshort")
FIG_DIR = os.path.join("tex", "fig")
TAB_DIR = os.path.join("tex", "tab")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

# Set Style
plt.style.use('seaborn-v0_8-paper')
plt.rcParams.update({
    "font.family": "serif",
    "axes.labelsize": 12,
    "font.size": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.figsize": (10, 6),
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3
})

def save_plot(name):
    plt.tight_layout()
    # Ensure prefix 5_
    if not name.startswith("5_"):
        name = f"5_{name}"
    plt.savefig(os.path.join(FIG_DIR, f"{name}.pdf"))
    plt.close()
    print(f"   - Saved plot: {name}.pdf")

def save_table(df, name, caption):
    # Ensure prefix 5_
    if not name.startswith("5_"):
        name = f"5_{name}"
    
    # Escape special characters for LaTeX
    df_latex = df.copy()
    
    # Helper to escape strings
    def escape_tex(x):
        if isinstance(x, str):
            return x.replace('_', r'\_').replace('%', r'\%')
        return x

    # Apply to index if it's strings
    if df_latex.index.dtype == 'object':
        df_latex.index = df_latex.index.map(escape_tex)
    elif isinstance(df_latex.index, pd.MultiIndex):
        new_levels = [level.map(escape_tex) if level.dtype == 'object' else level for level in df_latex.index.levels]
        df_latex.index = df_latex.index.set_levels(new_levels)

    # Apply to columns
    df_latex.columns = [escape_tex(c) for c in df_latex.columns]
    
    # Apply to values
    for col in df_latex.select_dtypes(include=['object']):
        df_latex[col] = df_latex[col].map(escape_tex)

    latex = df_latex.to_latex(index=True, float_format="%.3f", caption=caption, label=f"tab:{name}", escape=False)
    with open(os.path.join(TAB_DIR, f"{name}.tex"), "w") as f:
        f.write(latex)
    print(f"   - Saved table: {name}.tex")

def plot_horizon_decay():
    print("\n📈 Generating Figure 1: Alpha Horizon Decay Structure...")
    path = os.path.join(ALPHA_DECAY_DIR, "ic_decay_raw_data.csv")
    if not os.path.exists(path):
        print(f"   ⚠️ File not found: {path}")
        return
        
    df = pd.read_csv(path)
    
    plt.figure(figsize=(10, 6))
    
    # Plot High MI
    sns.lineplot(
        data=df, x='Lag', y='IC', hue='Group', 
        palette={'High MI': '#D62728', 'Low MI': '#1F77B4'},
        style='Group', markers=True, dashes=False, err_style='band', ci=95
    )
    
    plt.xlabel('Lag Days')
    plt.ylabel('Information Coefficient (IC)')
    plt.title('Alpha Horizon Decay: High vs Low Mutual Information')
    plt.legend(title='Group')
    save_plot("fig1_horizon_decay")

def plot_rolling_decay():
    print("\n📈 Generating Figure 2: Time-Varying Alpha Decay...")
    path = os.path.join(ALPHA_DECAY_DIR, "decay_raw_data.csv")
    if not os.path.exists(path):
        print(f"   ⚠️ File not found: {path}")
        return

    df = pd.read_csv(path)
    df['OOS_Start'] = pd.to_datetime(df['OOS_Start'])
    
    plt.figure(figsize=(12, 6))
    
    # Aggregate by date
    agg = df.groupby(['OOS_Start', 'Group'])['Decay_Ratio'].mean().reset_index()
    
    sns.lineplot(
        data=agg, x='OOS_Start', y='Decay_Ratio', hue='Group',
        palette={'High MI': '#D62728', 'Low MI': '#1F77B4'},
        marker='o'
    )
    
    plt.xlabel('Rolling Window Start Date')
    plt.ylabel('Decay Ratio (1 - OOS/IS)')
    plt.title('Time-Varying Alpha Decay Ratio')
    plt.axhline(0, color='gray', linestyle='--')
    save_plot("fig2_rolling_decay")

def plot_resurrection_cumulative():
    print("\n📈 Generating Figure 3: Cumulative Returns of Resurrected Alphas...")
    path = os.path.join(LONGSHORT_DIR, "resurrection_vis_data.csv")
    if not os.path.exists(path):
        print(f"   ⚠️ File not found: {path}")
        return

    df = pd.read_csv(path)
    df['Dates'] = pd.to_datetime(df['Dates'])
    df.set_index('Dates', inplace=True)
    
    # Select the best performing alpha from previous step (e.g. alpha024)
    # We check columns
    alpha_name = "alpha024" # Example
    if f"{alpha_name}_Pre" not in df.columns:
        # Fallback to first available
        cols = [c for c in df.columns if "_Post" in c]
        if cols:
            alpha_name = cols[0].replace("_Post", "")
    
    if not alpha_name:
        print("   Warning: No alpha data found for visualization.")
        return

    plt.figure(figsize=(10, 6))
    
    # Calculate Cumulative Returns
    cum_pre = (1 + df[f"{alpha_name}_Pre"]).cumprod()
    cum_post = (1 + df[f"{alpha_name}_Post"]).cumprod()
    
    plt.plot(cum_pre.index, cum_pre, label=f'Original {alpha_name} (Linear)', color='gray', linestyle='--')
    plt.plot(cum_post.index, cum_post, label=f'Transformed {alpha_name}', color='#D62728', linewidth=2)
    
    plt.xlabel('Date')
    plt.ylabel('Cumulative Net Value')
    plt.title(f'Resurrection of {alpha_name}: Cumulative Returns Comparison')
    plt.legend()
    save_plot("fig3_resurrection_cumulative")

def table_descriptive():
    print("\n📋 Generating Table 1: Descriptive Statistics...")
    path = os.path.join(ALPHA_DECAY_DIR, "descriptive_stats.csv")
    if not os.path.exists(path):
        print(f"   ⚠️ File not found: {path}")
        return

    df = pd.read_csv(path)
    # Set index if it was flattened
    if 'Group' in df.columns and 'Metric' in df.columns:
        df = df.set_index(['Group', 'Metric'])
        
    save_table(df, "tab1_descriptive_stats", "Descriptive Statistics of Alpha Decay Metrics")

def table_regression():
    print("\n📋 Generating Table 2: Fama-MacBeth Regression...")
    path = os.path.join(ALPHA_DECAY_DIR, "fama_macbeth_reg.csv")
    if not os.path.exists(path):
        print(f"   ⚠️ File not found: {path}")
        return

    df = pd.read_csv(path)
    if 'Factor' in df.columns:
        df = df.set_index('Factor')
        
    # Add significance stars if not present
    if 'p-value' in df.columns:
        df['Sig'] = df['p-value'].apply(lambda p: "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else "")
        
    save_table(df, "tab2_regression", "Fama-MacBeth Regression Results")

def table_resurrection():
    print("\n📋 Generating Table 3: Resurrection Performance...")
    path = os.path.join(LONGSHORT_DIR, "longshort_summary_data.csv")
    if not os.path.exists(path):
        print(f"   ⚠️ File not found: {path}")
        return

    df = pd.read_csv(path)
    
    # Calculate improvement if not present
    if 'Delta_Sharpe' not in df.columns:
        df['Delta_Sharpe'] = df['Post Sharpe'] - df['Pre Sharpe']
    
    save_table(df, "tab3_resurrection", "Performance Improvement of Resurrected Alphas")

def table_diff_tests():
    print("\n📋 Generating Table 4: Statistical Difference Tests...")
    path = os.path.join(ALPHA_DECAY_DIR, "diff_test_table.csv")
    if not os.path.exists(path):
        print(f"   ⚠️ File not found: {path}")
        return

    df = pd.read_csv(path)
    if 'Metric' in df.columns:
        df = df.set_index('Metric')
        
    save_table(df, "tab4_diff_tests", "Statistical Difference Tests (High vs Low MI)")

def main():
    print("🎨 Starting Visualization Generation...")
    
    plot_horizon_decay()
    plot_rolling_decay()
    plot_resurrection_cumulative()
    
    table_descriptive()
    table_regression()
    table_resurrection()
    table_diff_tests()
    
    print("✅ All visualization tasks completed.")

if __name__ == "__main__":
    main()
