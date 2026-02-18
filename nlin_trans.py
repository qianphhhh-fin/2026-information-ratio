import pandas as pd
import numpy as np
from scipy import stats
from typing import Callable, Dict, Union

class NonlinearTransforms:
    """
    A library of nonlinear transformation functions for factor engineering.
    Refactored to support vectorized operations on DataFrames for performance.
    """

    @staticmethod
    def _clean_input(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Helper to handle Inf/NaNs by forward filling or replacing with 0."""
        # Replace infs with NaN
        s = s.replace([np.inf, -np.inf], np.nan)
        # Forward fill (column-wise for DataFrame)
        s = s.fillna(method='ffill')
        # Fill remaining NaNs with 0
        return s.fillna(0)

    @staticmethod
    def poly_2(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Polynomial expansion: x^2 * sign(x) to preserve directionality."""
        s = NonlinearTransforms._clean_input(s)
        return np.sign(s) * np.power(s, 2)

    @staticmethod
    def poly_3(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Polynomial expansion: x^3."""
        s = NonlinearTransforms._clean_input(s)
        return np.power(s, 3)

    @staticmethod
    def winsorize_1(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Clip values to 1st and 99th percentiles."""
        s = NonlinearTransforms._clean_input(s)
        if isinstance(s, pd.DataFrame):
            # Calculate quantiles for each column
            lower = s.quantile(0.01)
            upper = s.quantile(0.99)
            return s.clip(lower, upper, axis=1)
        else:
            lower = s.quantile(0.01)
            upper = s.quantile(0.99)
            return s.clip(lower, upper)
    
    @staticmethod
    def winsorize_5(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Clip values to 5th and 95th percentiles."""
        s = NonlinearTransforms._clean_input(s)
        if isinstance(s, pd.DataFrame):
            lower = s.quantile(0.05)
            upper = s.quantile(0.95)
            return s.clip(lower, upper, axis=1)
        else:
            lower = s.quantile(0.05)
            upper = s.quantile(0.95)
            return s.clip(lower, upper)

    @staticmethod
    def sigmoid(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Sigmoid activation: 1 / (1 + exp(-zscore(x)))."""
        s = NonlinearTransforms._clean_input(s)
        # Z-score first to normalize scale for sigmoid
        # Vectorized for DataFrame: mean() returns Series, subtraction broadcasts
        z = (s - s.mean()) / (s.std() + 1e-6)
        return 1 / (1 + np.exp(-z))

    @staticmethod
    def tanh(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Hyperbolic tangent activation."""
        s = NonlinearTransforms._clean_input(s)
        z = (s - s.mean()) / (s.std() + 1e-6)
        return np.tanh(z)
    
    @staticmethod
    def softsign(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Softsign activation: x / (1 + |x|)."""
        s = NonlinearTransforms._clean_input(s)
        z = (s - s.mean()) / (s.std() + 1e-6)
        return z / (1 + np.abs(z))

    @staticmethod
    def box_cox(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Box-Cox transformation (requires positive values)."""
        # Scipy boxcox is 1D only. For DataFrame, we must apply or loop.
        # Since boxcox optimization is iterative, vectorization is hard.
        # We fall back to apply for DataFrame.
        if isinstance(s, pd.DataFrame):
            return s.apply(NonlinearTransforms.box_cox)
            
        s = NonlinearTransforms._clean_input(s)
        # Shift to make positive
        min_val = s.min()
        if min_val <= 0:
            s_shifted = s - min_val + 1e-3
        else:
            s_shifted = s
        
        try:
            transformed, _ = stats.boxcox(s_shifted)
            return pd.Series(transformed, index=s.index)
        except:
            return s # Fallback

    @staticmethod
    def yeo_johnson(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Yeo-Johnson transformation."""
        if isinstance(s, pd.DataFrame):
            return s.apply(NonlinearTransforms.yeo_johnson)
            
        s = NonlinearTransforms._clean_input(s)
        try:
            transformed, _ = stats.yeojohnson(s)
            return pd.Series(transformed, index=s.index)
        except:
            return s

    @staticmethod
    def power_05(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Signed Square Root: sqrt(|x|) * sign(x)."""
        s = NonlinearTransforms._clean_input(s)
        return np.sqrt(np.abs(s)) * np.sign(s)

    @staticmethod
    def log_abs(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Log of absolute value: log(|x| + 1) * sign(x)."""
        s = NonlinearTransforms._clean_input(s)
        return np.log1p(np.abs(s)) * np.sign(s)

    @staticmethod
    def exp_norm(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Exponential of normalized data: exp(z-score)."""
        s = NonlinearTransforms._clean_input(s)
        z = (s - s.mean()) / (s.std() + 1e-6)
        return np.exp(z)

    @staticmethod
    def rank_pct(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Percentile Rank."""
        s = NonlinearTransforms._clean_input(s)
        return s.rank(pct=True)

    @staticmethod
    def zscore_roll_20(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Rolling Z-Score (Window 20)."""
        s = NonlinearTransforms._clean_input(s)
        roll_mean = s.rolling(window=20, min_periods=5).mean()
        roll_std = s.rolling(window=20, min_periods=5).std()
        return ((s - roll_mean) / (roll_std + 1e-6)).fillna(0)

    @staticmethod
    def mad_robust(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
        """Robust scaling using Median Absolute Deviation."""
        s = NonlinearTransforms._clean_input(s)
        median = s.median()
        # For DataFrame, median is a Series. s - median broadcasts.
        # np.abs(s - median) works.
        # np.median works on flattened array by default, we need axis=0
        if isinstance(s, pd.DataFrame):
            mad = (s - median).abs().median()
        else:
            mad = np.median(np.abs(s - median))
            
        return (s - median) / (mad + 1e-6)

    @staticmethod
    def mirror_log(s: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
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
