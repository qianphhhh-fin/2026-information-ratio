import numpy as np
from src import config

class DataGenerator:
    def __init__(self, T=config.T):
        self.T = T
    
    def generate_linear(self, seed):
        np.random.seed(seed)
        rho = 0.6
        cov = [[1, rho], [rho, 1]]
        data = np.random.multivariate_normal([0, 0], cov, size=self.T)
        return data[:, 0], data[:, 1] # factor, ret

    def generate_nonlinear(self, seed):
        """Parabolic relationship: y = x^2"""
        np.random.seed(seed)
        x = np.random.normal(0, 1, self.T)
        noise = np.random.normal(0, 1, self.T)
        # y depends on x^2. 
        # Note: If x is N(0,1), x^2 is Chi-sq.
        # To make it look like a factor, we might want x to predict direction?
        # If y = x^2, knowing x tells us y is positive, but linear correlation is 0.
        y = x**2 + noise
        
        # Standardize
        x = (x - np.mean(x)) / np.std(x)
        y = (y - np.mean(y)) / np.std(y)
        return x, y

    def generate_regime_shift(self, seed):
        """Correlation flips sign halfway"""
        np.random.seed(seed)
        T_half = self.T // 2
        
        # Regime 1: Positive Corr
        cov1 = [[1, 0.8], [0.8, 1]]
        data1 = np.random.multivariate_normal([0, 0], cov1, size=T_half)
        
        # Regime 2: Negative Corr
        cov2 = [[1, -0.8], [-0.8, 1]]
        data2 = np.random.multivariate_normal([0, 0], cov2, size=self.T - T_half)
        
        data = np.vstack([data1, data2])
        return data[:, 0], data[:, 1]

    def generate_spurious(self, seed):
        """High autocorrelation, no causal link"""
        np.random.seed(seed)
        rho_auto = 0.95
        
        def ar1(n, rho):
            x = np.zeros(n)
            w = np.random.normal(0, 1, n)
            x[0] = w[0]
            for t in range(1, n):
                x[t] = rho * x[t-1] + w[t]
            return x
            
        x = ar1(self.T, rho_auto)
        # y is generated independently with same rho
        # Important: Reset seed or use different noise?
        # np.random.normal continues the stream, so it's independent noise.
        y = ar1(self.T, rho_auto)
        
        x = (x - np.mean(x)) / np.std(x)
        y = (y - np.mean(y)) / np.std(y)
        return x, y

    def generate_tail_risk(self, seed):
        """Skewed/Fat-tailed returns (Selling options)"""
        np.random.seed(seed)
        
        # Strategy: High win rate, large loss
        # y represents the strategy return
        u = np.random.uniform(0, 1, self.T)
        # 95% prob of +0.1, 5% prob of -3.0
        y = np.where(u > 0.05, 0.1, -3.0) + np.random.normal(0, 0.1, self.T)
        
        # Factor x: Let's say factor x is the signal that generated this.
        # If the strategy is "Always Sell Puts", x might be constant or weakly correlated.
        # For validation, let's assume x is a "good" predictor of this "bad" distribution.
        x = y + np.random.normal(0, 0.5, self.T)
        
        x = (x - np.mean(x)) / np.std(x)
        y = (y - np.mean(y)) / np.std(y)
        return x, y
        
    def generate_zoo(self, n_per_type=config.N_SIM_PER_TYPE):
        zoo = []
        scenarios = [
            ('Linear', self.generate_linear, 0),
            ('NonLinear', self.generate_nonlinear, 10000),
            ('RegimeShift', self.generate_regime_shift, 20000),
            ('Spurious', self.generate_spurious, 30000),
            ('TailRisk', self.generate_tail_risk, 40000)
        ]
        
        for name, func, seed_offset in scenarios:
            for i in range(n_per_type):
                seed = config.GLOBAL_SEED + seed_offset + i
                f, r = func(seed)
                zoo.append({
                    'type': name,
                    'id': f"{name}_{i}",
                    'factor': f,
                    'ret': r
                })
        return zoo
