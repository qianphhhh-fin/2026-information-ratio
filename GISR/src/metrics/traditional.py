import numpy as np
from .base import BaseMetric
from src import config

class NaiveSR(BaseMetric):
    def calculate(self, factor, ret, **kwargs):
        # Strategy Return = factor * ret
        # Assuming factor is position sizing/direction.
        strat_ret = factor * ret
        mu = np.mean(strat_ret)
        sigma = np.std(strat_ret)
        
        if sigma < 1e-9:
            return 0.0
            
        return (mu / sigma) * np.sqrt(config.TRADING_DAYS)

class LoASR(BaseMetric):
    def calculate(self, factor, ret, **kwargs):
        strat_ret = factor * ret
        
        # 1. Basic SR
        sr_naive = NaiveSR().calculate(factor, ret)
        
        # 2. Lag-1 Autocorrelation of Returns
        if len(strat_ret) < 2: return 0.0
        rho = np.corrcoef(strat_ret[:-1], strat_ret[1:])[0, 1]
        
        if np.isnan(rho): rho = 0.0
        
        # 3. Lo's Penalty (Illiquidity adjustment)
        # ASR = SR / sqrt(1 + 2*rho + ...)
        # Using Lag-1 approximation
        if rho < -0.5: rho = -0.5 # Avoid sqrt negative
        
        adjustment = np.sqrt(1 + 2 * rho)
        if adjustment < 1e-6: adjustment = 1e-6
            
        return sr_naive / adjustment
