import pandas as pd
import numpy as np
import os
import warnings
import qlib
from qlib.data import D
from scipy.stats import pearsonr, rankdata
from gplearn.genetic import SymbolicRegressor
from gplearn.functions import make_function
from gplearn.fitness import make_fitness
from MI import calc_mi_ensemble

# Configuration
warnings.filterwarnings('ignore')
RESULT_DIR = os.path.join("result", "gp_mining")
os.makedirs(RESULT_DIR, exist_ok=True)
SEED = 42
np.random.seed(SEED)

# Data Periods
TRAIN_START = "2020-01-01"
TRAIN_END = "2021-12-31"
TEST_START = "2022-01-01"
TEST_END = "2023-12-31"

def load_data():
    print("📂 Loading data from Qlib...")
    try:
        qlib.init(provider_uri='~/.qlib/qlib_data/cn_data')
    except:
        pass

    # Load data covering Train + Test
    start_time = "2019-01-01" # Buffer
    end_time = "2024-01-01"
    
    fields = ['$open', '$high', '$low', '$close', '$volume', '$amount', '$vwap']
    instruments = D.instruments(market='csi300')
    df = D.features(instruments, fields=fields, start_time=start_time, end_time=end_time)
    
    # Preprocess
    df = df.dropna()
    
    # Feature Engineering (Base Features for GP)
    # Convert MultiIndex to simple features
    # Note: GP handles cross-sectional or time-series logic depending on input
    # Here we treat each row as a sample (Cross-sectional GP)
    # Features: Open, High, Low, Close, Volume (Normalized)
    
    data = df.copy()
    data.columns = [c.replace('$', '') for c in data.columns]
    
    # Calculate Returns (Target)
    # Group by instrument to shift correctly
    data['fwd_ret'] = data.groupby(level='instrument')['close'].pct_change().shift(-1)
    
    # Normalize features (e.g., div close) to make them scale-invariant
    # Simple normalization: Price / Close, Volume / MA(Volume)
    # For simplicity in this demo, we use raw ratios
    data['open_n'] = data['open'] / data['close']
    data['high_n'] = data['high'] / data['close']
    data['low_n'] = data['low'] / data['close']
    data['close_n'] = 1.0 # Redundant but keeps shape
    data['volume_n'] = data.groupby(level='instrument')['volume'].transform(lambda x: x / x.rolling(20).mean())
    data['amount_n'] = data.groupby(level='instrument')['amount'].transform(lambda x: x / x.rolling(20).mean())
    
    data = data.dropna()
    
    # Train/Test Split
    train_mask = (data.index.get_level_values('datetime') >= TRAIN_START) & (data.index.get_level_values('datetime') <= TRAIN_END)
    test_mask = (data.index.get_level_values('datetime') >= TEST_START) & (data.index.get_level_values('datetime') <= TEST_END)
    
    # Select Features for GP
    feature_cols = ['open_n', 'high_n', 'low_n', 'volume_n', 'amount_n']
    
    X_train = data.loc[train_mask, feature_cols].values
    y_train = data.loc[train_mask, 'fwd_ret'].values
    
    X_test = data.loc[test_mask, feature_cols].values
    y_test = data.loc[test_mask, 'fwd_ret'].values
    
    # Limit sample size for GP speed (Random Sample)
    # GP is very slow with 100k+ points
    sample_size = 20000
    if len(X_train) > sample_size:
        idx = np.random.choice(len(X_train), sample_size, replace=False)
        X_train_gp = X_train[idx]
        y_train_gp = y_train[idx]
    else:
        X_train_gp = X_train
        y_train_gp = y_train
        
    print(f"   Train Shape: {X_train_gp.shape}, Test Shape: {X_test.shape}")
    return X_train_gp, y_train_gp, X_test, y_test, feature_cols

# --- Protected Functions ---
def _protected_div(x1, x2):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.abs(x2) > 0.001, np.divide(x1, x2), 1.)

def _protected_sqrt(x1):
    return np.sqrt(np.abs(x1))

def _protected_log(x1):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.abs(x1) > 0.001, np.log(np.abs(x1)), 0.)

def _protected_inv(x1):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.abs(x1) > 0.001, 1. / x1, 0.)

# Make functions
p_div = make_function(function=_protected_div, name='div', arity=2)
p_sqrt = make_function(function=_protected_sqrt, name='sqrt', arity=1)
p_log = make_function(function=_protected_log, name='log', arity=1)
p_inv = make_function(function=_protected_inv, name='inv', arity=1)

function_set = ['add', 'sub', 'mul', p_div, p_sqrt, p_log, 'abs', 'neg', p_inv]

# --- Custom Fitness Functions ---

def _fitness_ic_logic(y, y_pred, w):
    # Check for NaNs/Infs
    if not np.all(np.isfinite(y_pred)):
        return 0.0
        
    # Standard Pearson IC
    if len(y) < 10: return 0.0
    try:
        ic = pearsonr(y, y_pred)[0]
        if np.isnan(ic): return 0.0
        return abs(ic) # We want high magnitude IC
    except:
        return 0.0

def _fitness_combined_logic(y, y_pred, w):
    # Check for NaNs/Infs
    if not np.all(np.isfinite(y_pred)):
        return 0.0

    # Combined: IC + MI
    if len(y) < 10: return 0.0
    
    try:
        # 1. IC
        ic = pearsonr(y, y_pred)[0]
        if np.isnan(ic): return 0.0
        ic = abs(ic)
        
        # 2. MI (Fast Estimate)
        if len(y) > 1000:
            idx = np.random.choice(len(y), 1000, replace=False)
            y_sub, yp_sub = y[idx], y_pred[idx]
        else:
            y_sub, yp_sub = y, y_pred
            
        # Use smaller neighbors for speed
        mi = calc_mi_ensemble(yp_sub, y_sub, sample_size=1000, n_neighbors_list=[5])
        if np.isnan(mi): mi = 0.0
        
        score = ic + (mi * 5.0) 
        return score
    except:
        return 0.0

# Register Fitness
fitness_ic = make_fitness(function=_fitness_ic_logic, greater_is_better=True)
fitness_combined = make_fitness(function=_fitness_combined_logic, greater_is_better=True)

def run_gp(X_train, y_train, feature_names, metric, name):
    print(f"\n🧬 Running GP Mining: {name}...")
    
    est = SymbolicRegressor(
        population_size=1000,
        generations=5, # Short generations for demo
        tournament_size=20,
        stopping_criteria=0.1,
        const_range=(-1.0, 1.0),
        p_crossover=0.7,
        p_subtree_mutation=0.1,
        p_hoist_mutation=0.05,
        p_point_mutation=0.1,
        metric=metric, # Custom Metric
        function_set=function_set, # Use protected functions
        feature_names=feature_names,
        verbose=1,
        random_state=SEED,
        n_jobs=1 
    )
    
    est.fit(X_train, y_train)
    return est

def evaluate_alpha(est, X_test, y_test):
    # Predict
    y_pred = est.predict(X_test)
    
    # Calculate Metrics
    ic, _ = pearsonr(y_pred, y_test)
    
    # MI
    mi = calc_mi_ensemble(y_pred, y_test, sample_size=5000)
    
    return {
        'Formula': str(est._program),
        'IC_OOS': ic,
        'MI_OOS': mi,
        'Fitness_OOS': abs(ic) + (mi * 5.0)
    }

def main():
    X_train, y_train, X_test, y_test, feats = load_data()
    
    results = []
    
    # 1. Baseline: IC Only
    est_ic = run_gp(X_train, y_train, feats, fitness_ic, "Baseline (IC Only)")
    res_ic = evaluate_alpha(est_ic, X_test, y_test)
    res_ic['Method'] = 'Baseline (IC)'
    results.append(res_ic)
    print(f"   -> Found: {res_ic['Formula']}")
    print(f"   -> OOS IC: {res_ic['IC_OOS']:.4f}, MI: {res_ic['MI_OOS']:.4f}")
    
    # 2. Proposed: IC + MI
    est_mi = run_gp(X_train, y_train, feats, fitness_combined, "Proposed (IC + MI)")
    res_mi = evaluate_alpha(est_mi, X_test, y_test)
    res_mi['Method'] = 'Proposed (IC + MI)'
    results.append(res_mi)
    print(f"   -> Found: {res_mi['Formula']}")
    print(f"   -> OOS IC: {res_mi['IC_OOS']:.4f}, MI: {res_mi['MI_OOS']:.4f}")
    
    # Save Results
    df_res = pd.DataFrame(results)
    df_res.to_csv(os.path.join(RESULT_DIR, "gp_mining_comparison.csv"), index=False)
    
    # Save TeX with formatted formulas
    TEX_TAB_DIR = os.path.join("tex", "tab")
    os.makedirs(TEX_TAB_DIR, exist_ok=True)
    tex_path = os.path.join(TEX_TAB_DIR, "6_gp_mining_comparison.tex")
    
    # Create a display copy for LaTeX
    df_disp = df_res.copy()
    
    # 1. Truncate long formulas and add a Note
    # We will use a "Formula ID" or similar if it's too long, but simple truncation with ... is better for now
    # Or better: wrap in \parbox
    
    def format_formula(x):
        if len(str(x)) > 50:
            # Split into chunks of 50 chars
            chunks = [str(x)[i:i+50] for i in range(0, len(str(x)), 50)]
            return " ".join(chunks) # LaTeX will wrap spaces in p{} column
        return str(x)

    # df_disp['Formula'] = df_disp['Formula'].apply(format_formula)
    
    # Use to_latex with column_format to enforce wrapping
    # Assume 4 columns: Method, IC, MI, Formula
    # l l l p{8cm}
    
    with open(tex_path, "w") as f:
        # We manually construct the table to ensure p{8cm} for Formula
        # This is more robust than pandas to_latex for specific column widths
        f.write("\\begin{tabular}{lllp{8cm}}\n")
        f.write("\\toprule\n")
        f.write("Method & IC OOS & MI OOS & Formula \\\\\n")
        f.write("\\midrule\n")
        
        for _, row in df_disp.iterrows():
            # Escape underscores for LaTeX
            method = row['Method'].replace('_', '\\_')
            formula = row['Formula'].replace('_', '\\_').replace('%', '\\%')
            
            # Allow break in formula at logical operators if needed, or just rely on p{} wrapping
            # Force break every 50 chars if no spaces
            if len(formula) > 50 and ' ' not in formula:
                 chunks = [formula[i:i+50] for i in range(0, len(formula), 50)]
                 formula = " ".join(chunks)
            
            f.write(f"{method} & {row['IC_OOS']:.4f} & {row['MI_OOS']:.4f} & {formula} \\\\\n")
            
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")

    print(f"💾 Saved TeX table to {tex_path}")

    print("\n✅ Mining Complete. Results saved.")
    print(df_res[['Method', 'IC_OOS', 'MI_OOS', 'Formula']].to_string())

if __name__ == "__main__":
    main()
