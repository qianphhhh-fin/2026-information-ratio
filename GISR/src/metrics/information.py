import numpy as np
from scipy.stats import rankdata
from .base import BaseMetric
from src.utils.math_tools import estimate_mi_ksg
from src import config

class DingSunIR(BaseMetric):
    def calculate(self, factor, ret, **kwargs):
        w = config.ROLLING_WINDOW
        if len(factor) < w: return 0.0
        
        ic_series = []
        # Stride for speed
        stride = 5 
        
        for t in range(w, len(factor), stride):
            f_win = factor[t-w:t]
            r_win = ret[t-w:t]
            # Pearson Correlation
            if np.std(f_win) == 0 or np.std(r_win) == 0:
                ic = 0
            else:
                ic = np.corrcoef(f_win, r_win)[0, 1]
            ic_series.append(ic)
            
        mu_ic = np.mean(ic_series)
        sigma_ic = np.std(ic_series)
        
        if sigma_ic < 1e-9:
            return 0.0
            
        return mu_ic / sigma_ic

class GISR(BaseMetric):
    def calculate(self, factor, ret, **kwargs):
        # 1. Rank Transform (Copula Space)
        f_rank = rankdata(factor) / len(factor)
        r_rank = rankdata(ret) / len(ret)
        
        # 2. Rolling MI
        w = config.ROLLING_WINDOW
        # Dynamic K based on window size: K = round(3 * ln(N))
        # This aligns with the empirical rule for optimal bias/variance tradeoff
        k = int(round(3 * np.log(w)))
        if k < 1: k = 1
        
        mi_series = []
        stride = 10 # Optimize for speed: calculate every 10th day
        
        if len(factor) < w: return 0.0
        
        for t in range(w, len(factor), stride):
            f_win = f_rank[t-w:t]
            r_win = r_rank[t-w:t]
            mi = estimate_mi_ksg(f_win, r_win, k)
            mi_series.append(mi)
            
        # 3. Convert to Generalized Correlation
        mi_arr = np.array(mi_series)
        # Ensure non-negative inside sqrt
        # rho = sqrt(1 - exp(-2*MI))
        rho_sq = 1 - np.exp(-2 * mi_arr)
        rho_sq = np.maximum(rho_sq, 0)
        rho_mi = np.sqrt(rho_sq)
        
        # [IMPROVEMENT 1] Signed MI
        # Assign the sign of Pearson correlation to MI-based Rho
        # This penalizes Regime Shifts (sign flipping) by increasing volatility or cancelling out mean
        rho_signed = []
        # Re-calculate sign using stride logic
        idx = 0
        for t in range(w, len(factor), stride):
            f_win = factor[t-w:t]
            r_win = ret[t-w:t]
            # Handle constant arrays
            if np.std(f_win) == 0 or np.std(r_win) == 0:
                corr_sign = 0
            else:
                corr_sign = np.sign(np.corrcoef(f_win, r_win)[0, 1])
                if corr_sign == 0: corr_sign = 1 # Fallback
            
            rho_signed.append(rho_mi[idx] * corr_sign)
            idx += 1
            
        rho_signed = np.array(rho_signed)

        # 4. Signal to Noise with Volatility Floor
        mu_mi = np.mean(rho_signed)
        sigma_mi = np.std(rho_signed)
        
        # [IMPROVEMENT 2] Volatility Floor
        # Prevent explosion when sigma is tiny (common in Spurious/NonLinear)
        # Floor is proportional to the signal strength or a small constant
        vol_floor = 0.05  # 5% volatility floor
        sigma_adj = max(sigma_mi, vol_floor)
        
        snr = mu_mi / sigma_adj
            
        # 5. Autocorrelation Penalty (on FACTOR)
        if len(factor) > 1:
            rho_auto = np.corrcoef(factor[:-1], factor[1:])[0, 1]
        else:
            rho_auto = 0
            
        if np.isnan(rho_auto): rho_auto = 0
        
        # [IMPROVEMENT 3] Exponential Penalty for Spurious
        # Lo's original penalty (1/sqrt) is too weak for rho=0.95
        # We use a sharper penalty: exp(-4 * rho^2) for high rho
        if rho_auto > 0.1:
            # Stronger decay: at rho=0.5 -> 0.36, at rho=0.9 -> 0.04
            penalty = np.exp(-3 * rho_auto**2)
        else:
            penalty = 1.0
            
        # 6. Final GISR
        # Annualized
        return snr * penalty * np.sqrt(config.TRADING_DAYS)
