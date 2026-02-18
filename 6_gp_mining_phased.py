import pandas as pd
import numpy as np
import os
import warnings
import qlib
from qlib.data import D
from scipy.stats import pearsonr
from scipy.special import expit as sigmoid_func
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

    start_time = "2019-01-01"
    end_time = "2024-01-01"
    
    fields = ['$open', '$high', '$low', '$close', '$volume', '$amount', '$vwap']
    instruments = D.instruments(market='csi300')
    df = D.features(instruments, fields=fields, start_time=start_time, end_time=end_time)
    
    df = df.dropna()
    data = df.copy()
    data.columns = [c.replace('$', '') for c in data.columns]
    
    # Target
    data['fwd_ret'] = data.groupby(level='instrument')['close'].pct_change().shift(-1)
    
    # Features (Normalized)
    data['open_n'] = data['open'] / data['close']
    data['high_n'] = data['high'] / data['close']
    data['low_n'] = data['low'] / data['close']
    data['close_n'] = 1.0
    data['volume_n'] = data.groupby(level='instrument')['volume'].transform(lambda x: x / x.rolling(20).mean())
    data['amount_n'] = data.groupby(level='instrument')['amount'].transform(lambda x: x / x.rolling(20).mean())
    
    data = data.dropna()
    
    train_mask = (data.index.get_level_values('datetime') >= TRAIN_START) & (data.index.get_level_values('datetime') <= TRAIN_END)
    test_mask = (data.index.get_level_values('datetime') >= TEST_START) & (data.index.get_level_values('datetime') <= TEST_END)
    
    feature_cols = ['open_n', 'high_n', 'low_n', 'volume_n', 'amount_n']
    
    X_train = data.loc[train_mask, feature_cols].values
    y_train = data.loc[train_mask, 'fwd_ret'].values
    
    X_test = data.loc[test_mask, feature_cols].values
    y_test = data.loc[test_mask, 'fwd_ret'].values
    
    # Sample for GP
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

# --- Extended Function Set ---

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

def _sigmoid(x1):
    return sigmoid_func(x1)

def _tanh(x1):
    return np.tanh(x1)

def _signed_sq(x1):
    return np.sign(x1) * np.square(x1)

# Register Functions
p_div = make_function(function=_protected_div, name='div', arity=2)
p_sqrt = make_function(function=_protected_sqrt, name='sqrt', arity=1)
p_log = make_function(function=_protected_log, name='log', arity=1)
p_inv = make_function(function=_protected_inv, name='inv', arity=1)
p_sigmoid = make_function(function=_sigmoid, name='sigmoid', arity=1)
p_tanh = make_function(function=_tanh, name='tanh', arity=1)
p_signed_sq = make_function(function=_signed_sq, name='signed_sq', arity=1)

# Extended Set: Basic + Protected + Nonlinear Activations
function_set = ['add', 'sub', 'mul', p_div, p_sqrt, p_log, 'abs', 'neg', p_inv, 
                p_sigmoid, p_tanh, p_signed_sq]

# --- Fitness Functions ---

def _fitness_ic_logic(y, y_pred, w):
    if not np.all(np.isfinite(y_pred)): return 0.0
    if len(y) < 10: return 0.0
    try:
        ic = pearsonr(y, y_pred)[0]
        if np.isnan(ic): return 0.0
        return abs(ic)
    except:
        return 0.0

def _fitness_mi_logic(y, y_pred, w):
    if not np.all(np.isfinite(y_pred)): return 0.0
    if len(y) < 10: return 0.0
    try:
        # Fast MI estimate
        if len(y) > 1000:
            idx = np.random.choice(len(y), 1000, replace=False)
            y_sub, yp_sub = y[idx], y_pred[idx]
        else:
            y_sub, yp_sub = y, y_pred
            
        mi = calc_mi_ensemble(yp_sub, y_sub, sample_size=1000, n_neighbors_list=[5])
        if np.isnan(mi): return 0.0
        return mi
    except:
        return 0.0

fitness_ic = make_fitness(function=_fitness_ic_logic, greater_is_better=True)
fitness_mi = make_fitness(function=_fitness_mi_logic, greater_is_better=True)

# --- GP Runners ---

def run_baseline_gp(X_train, y_train, feature_names):
    print("\n🧬 Running Baseline GP (IC Only, 10 Gens)...")
    est = SymbolicRegressor(
        population_size=1000,
        generations=10,
        tournament_size=20,
        stopping_criteria=0.1,
        const_range=(-1.0, 1.0),
        p_crossover=0.7,
        p_subtree_mutation=0.1,
        metric=fitness_ic,
        function_set=function_set,
        feature_names=feature_names,
        verbose=1,
        random_state=SEED,
        n_jobs=1
    )
    est.fit(X_train, y_train)
    return est

def run_phased_gp(X_train, y_train, feature_names):
    print("\n🧬 Running Phased GP (Phase 1: MI -> Phase 2: IC)...")
    
    # Phase 1: MI
    print("   -> Phase 1: Exploration (MI Fitness, 5 Gens)...")
    est = SymbolicRegressor(
        population_size=1000,
        generations=5,
        tournament_size=20,
        stopping_criteria=0.1, # Don't stop early usually
        const_range=(-1.0, 1.0),
        p_crossover=0.7,
        p_subtree_mutation=0.1,
        metric=fitness_mi, # MI Fitness
        function_set=function_set,
        feature_names=feature_names,
        verbose=1,
        random_state=SEED,
        n_jobs=1,
        warm_start=True # Enable warm start
    )
    est.fit(X_train, y_train)
    print(f"      Best Phase 1 Formula: {est._program}")
    
    # Phase 2: IC
    print("   -> Phase 2: Exploitation (IC Fitness, +5 Gens)...")
    est.set_params(generations=10, metric=fitness_ic)
    est.fit(X_train, y_train)
    
    return est

def evaluate_alpha(est, X_test, y_test):
    y_pred = est.predict(X_test)
    ic, _ = pearsonr(y_pred, y_test)
    mi = calc_mi_ensemble(y_pred, y_test, sample_size=5000)
    return {
        'Formula': str(est._program),
        'IC_OOS': ic,
        'MI_OOS': mi
    }

def main():
    X_train, y_train, X_test, y_test, feats = load_data()
    
    results = []
    
    # 1. Baseline
    est_base = run_baseline_gp(X_train, y_train, feats)
    res_base = evaluate_alpha(est_base, X_test, y_test)
    res_base['Method'] = 'Baseline (IC Only)'
    results.append(res_base)
    
    # 2. Phased
    est_phase = run_phased_gp(X_train, y_train, feats)
    res_phase = evaluate_alpha(est_phase, X_test, y_test)
    res_phase['Method'] = 'Phased (MI $\\rightarrow$ IC)'
    results.append(res_phase)
    
    # Save
    df_res = pd.DataFrame(results)
    df_res.to_csv(os.path.join(RESULT_DIR, "gp_phased_results.csv"), index=False)
    
    # Save TeX with formatted formulas
    TEX_TAB_DIR = os.path.join("tex", "tab")
    os.makedirs(TEX_TAB_DIR, exist_ok=True)
    tex_path = os.path.join(TEX_TAB_DIR, "6_gp_phased_results.tex")
    
    # Custom export to handle long formulas
    with open(tex_path, "w") as f:
        f.write("\\begin{tabular}{lllp{8cm}}\n")
        f.write("\\toprule\n")
        f.write("Method & IC OOS & MI OOS & Formula \\\\\n")
        f.write("\\midrule\n")
        
        for row in results:
            method = row['Method'].replace('_', '\\_')
            ic = row['IC_OOS']
            mi = row['MI_OOS']
            formula = row['Formula'].replace('_', '\\_').replace('%', '\\%')
            
            # Simple manual wrapping if no spaces (e.g. nested functions)
            # Insert a space after every 40 chars to allow p{} to wrap
            if len(formula) > 40 and ' ' not in formula:
                chunks = [formula[i:i+40] for i in range(0, len(formula), 40)]
                formula = " ".join(chunks)
                
            f.write(f"{method} & {ic:.4f} & {mi:.4f} & {formula} \\\\\n")
            
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")

    print(f"💾 Saved TeX table to {tex_path}")

    print("\n✅ Phased Mining Complete. Results:")
    print(df_res[['Method', 'IC_OOS', 'MI_OOS', 'Formula']].to_string())

if __name__ == "__main__":
    main()
