import pandas as pd
import numpy as np
from scipy import stats
from typing import Callable, Dict

class NonlinearTransforms:
    """
    A library of nonlinear transformation functions for factor engineering.
    All functions take a pd.Series as input and return a pd.Series of the same length.
    """

    @staticmethod
    def _clean_input(s: pd.Series) -> pd.Series:
        """Helper to handle Inf/NaNs by forward filling or replacing with 0."""
        return s.replace([np.inf, -np.inf], np.nan).fillna(method='ffill').fillna(0)

    @staticmethod
    def poly_2(s: pd.Series) -> pd.Series:
        """Polynomial expansion: x^2 * sign(x) to preserve directionality."""
        s = NonlinearTransforms._clean_input(s)
        return np.sign(s) * np.power(s, 2)

    @staticmethod
    def poly_3(s: pd.Series) -> pd.Series:
        """Polynomial expansion: x^3."""
        s = NonlinearTransforms._clean_input(s)
        return np.power(s, 3)

    @staticmethod
    def winsorize_1(s: pd.Series) -> pd.Series:
        """Clip values to 1st and 99th percentiles."""
        s = NonlinearTransforms._clean_input(s)
        lower = s.quantile(0.01)
        upper = s.quantile(0.99)
        return s.clip(lower, upper)
    
    @staticmethod
    def winsorize_5(s: pd.Series) -> pd.Series:
        """Clip values to 5th and 95th percentiles."""
        s = NonlinearTransforms._clean_input(s)
        lower = s.quantile(0.05)
        upper = s.quantile(0.95)
        return s.clip(lower, upper)

    @staticmethod
    def sigmoid(s: pd.Series) -> pd.Series:
        """Sigmoid activation: 1 / (1 + exp(-zscore(x)))."""
        s = NonlinearTransforms._clean_input(s)
        # Z-score first to normalize scale for sigmoid
        z = (s - s.mean()) / (s.std() + 1e-6)
        return 1 / (1 + np.exp(-z))

    @staticmethod
    def tanh(s: pd.Series) -> pd.Series:
        """Hyperbolic tangent activation."""
        s = NonlinearTransforms._clean_input(s)
        z = (s - s.mean()) / (s.std() + 1e-6)
        return np.tanh(z)
    
    @staticmethod
    def softsign(s: pd.Series) -> pd.Series:
        """Softsign activation: x / (1 + |x|)."""
        s = NonlinearTransforms._clean_input(s)
        z = (s - s.mean()) / (s.std() + 1e-6)
        return z / (1 + np.abs(z))

    @staticmethod
    def box_cox(s: pd.Series) -> pd.Series:
        """Box-Cox transformation (requires positive values). Shifts data to be positive."""
        s = NonlinearTransforms._clean_input(s)
        # Shift to make positive
        min_val = s.min()
        if min_val <= 0:
            s_shifted = s - min_val + 1e-3
        else:
            s_shifted = s
        
        # Scipy boxcox returns (transformed_array, lambda)
        # We just need the array. Using lmbda=None finds optimal lambda.
        try:
            transformed, _ = stats.boxcox(s_shifted)
            return pd.Series(transformed, index=s.index)
        except:
            return s # Fallback

    @staticmethod
    def yeo_johnson(s: pd.Series) -> pd.Series:
        """Yeo-Johnson transformation (works with negative values)."""
        s = NonlinearTransforms._clean_input(s)
        try:
            transformed, _ = stats.yeojohnson(s)
            return pd.Series(transformed, index=s.index)
        except:
            return s

    @staticmethod
    def power_05(s: pd.Series) -> pd.Series:
        """Signed Square Root: sqrt(|x|) * sign(x)."""
        s = NonlinearTransforms._clean_input(s)
        return np.sqrt(np.abs(s)) * np.sign(s)

    @staticmethod
    def log_abs(s: pd.Series) -> pd.Series:
        """Log of absolute value: log(|x| + 1) * sign(x)."""
        s = NonlinearTransforms._clean_input(s)
        return np.log1p(np.abs(s)) * np.sign(s)

    @staticmethod
    def exp_norm(s: pd.Series) -> pd.Series:
        """Exponential of normalized data: exp(z-score)."""
        s = NonlinearTransforms._clean_input(s)
        z = (s - s.mean()) / (s.std() + 1e-6)
        return np.exp(z)

    @staticmethod
    def rank_pct(s: pd.Series) -> pd.Series:
        """Percentile Rank."""
        s = NonlinearTransforms._clean_input(s)
        return s.rank(pct=True)

    @staticmethod
    def zscore_roll_20(s: pd.Series) -> pd.Series:
        """Rolling Z-Score (Window 20)."""
        s = NonlinearTransforms._clean_input(s)
        roll_mean = s.rolling(window=20, min_periods=5).mean()
        roll_std = s.rolling(window=20, min_periods=5).std()
        return ((s - roll_mean) / (roll_std + 1e-6)).fillna(0)

    @staticmethod
    def mad_robust(s: pd.Series) -> pd.Series:
        """Robust scaling using Median Absolute Deviation."""
        s = NonlinearTransforms._clean_input(s)
        median = s.median()
        mad = np.median(np.abs(s - median))
        return (s - median) / (mad + 1e-6)

    @staticmethod
    def mirror_log(s: pd.Series) -> pd.Series:
        """Mirror Log: log(x) for x>0, -log(-x) for x<0."""
        s = NonlinearTransforms._clean_input(s)
        return np.sign(s) * np.log(np.abs(s) + 1)

    @classmethod
    def get_all_transforms(cls) -> Dict[str, Callable]:
        """Returns a dictionary of all transform functions."""
        return {
            name: func for name, func in cls.__dict__.items()
            if callable(func) and not name.startswith("_") and name != "get_all_transforms"
        }
