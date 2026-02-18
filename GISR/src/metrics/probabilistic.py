import numpy as np
import scipy.stats as stats
from .base import BaseMetric
from .traditional import NaiveSR

class PSR(BaseMetric):
    def calculate(self, factor, ret, benchmark_sr=0.0, **kwargs):
        strat_ret = factor * ret
        sr = NaiveSR().calculate(factor, ret)
        
        # Moments
        skew = stats.skew(strat_ret)
        # Fisher kurtosis (normal=0), we need Pearson (normal=3) for formula?
        # Bailey de Prado (2012) uses centered moments.
        # Formula: (Kurt - 1)/4 * SR^2. 
        # Usually implies Kurtosis is the 4th moment (approx 3 for normal).
        # Scipy kurtosis is excess (approx 0).
        kurt_pearson = stats.kurtosis(strat_ret) + 3
        
        n = len(strat_ret)
        numerator = (sr - benchmark_sr) * np.sqrt(n - 1)
        denom_sq = 1 - skew * sr + (kurt_pearson - 1) / 4 * sr**2
        
        if denom_sq <= 0:
            denominator = 1e-6 # Should not happen for reasonable SR
        else:
            denominator = np.sqrt(denom_sq)
            
        z = numerator / denominator
        return stats.norm.cdf(z)

class DSR(BaseMetric):
    def calculate(self, factor, ret, sr_var=1.0, n_trials=100, **kwargs):
        """
        Deflated Sharpe Ratio.
        Requires global context: sr_var (variance of SRs in the pool), n_trials.
        """
        # Euler-Mascheroni constant
        gamma = 0.5772156649
        
        # Expected Maximum SR under Null Hypothesis (Random selection from N trials)
        # E[Max] approx sigma * sqrt(2lnN)
        # More precise formula from Bailey de Prado (2014):
        # SR* = sqrt(Var) * ( (1-gamma)*Z^-1(1 - 1/N) + gamma*Z^-1(1 - 1/(N*e)) )
        
        # Avoid log(0)
        if n_trials < 2: n_trials = 2
        
        term1 = (1 - gamma) * stats.norm.ppf(1 - 1/n_trials)
        term2 = gamma * stats.norm.ppf(1 - 1/(n_trials * np.e))
        
        benchmark_sr = np.sqrt(sr_var) * (term1 + term2)
        
        # Pass this benchmark to PSR
        return PSR().calculate(factor, ret, benchmark_sr=benchmark_sr)
