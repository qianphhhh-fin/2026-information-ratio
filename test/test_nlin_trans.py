import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add parent directory to path to import nlin_trans
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from old.nlin_trans import NonlinearTransforms

@pytest.fixture
def sample_series():
    """Create a sample series with normal values, NaN, and Inf."""
    return pd.Series([1.0, 2.0, -1.0, 0.0, np.nan, np.inf, -np.inf, 5.0, -5.0])

@pytest.fixture
def transforms():
    return NonlinearTransforms.get_all_transforms()

def test_transforms_output_shape(sample_series, transforms):
    """Verify that all transforms return a Series of the same length."""
    for name, func in transforms.items():
        result = func(sample_series)
        assert len(result) == len(sample_series), f"{name} failed length check"
        assert isinstance(result, pd.Series), f"{name} failed type check"

def test_transforms_no_nan_inf(sample_series, transforms):
    """Verify that outputs do not contain NaNs or Infs."""
    for name, func in transforms.items():
        result = func(sample_series)
        assert not result.isnull().any(), f"{name} produced NaNs"
        assert not np.isinf(result).any(), f"{name} produced Infs"

def test_specific_logic():
    """Test logic of specific key functions."""
    s = pd.Series([2.0, -2.0, 0.0])
    
    # Poly 2: x^2 * sign(x) -> 4, -4, 0
    res = NonlinearTransforms.poly_2(s)
    assert res.iloc[0] == 4.0
    assert res.iloc[1] == -4.0
    
    # Winsorize
    s_long = pd.Series(range(100))
    res = NonlinearTransforms.winsorize_5(s_long)
    assert res.min() == s_long.quantile(0.05)
    assert res.max() == s_long.quantile(0.95)

def test_positive_transforms():
    """Test transforms that require positive inputs or shift data."""
    s = pd.Series([-10.0, 0.0, 10.0])
    
    # Box-Cox handles negative via internal shifting
    res = NonlinearTransforms.box_cox(s)
    assert len(res) == 3
    assert not res.isnull().any()
