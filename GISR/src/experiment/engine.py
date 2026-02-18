import pandas as pd
import numpy as np
from src.data.generator import DataGenerator
from src.metrics.traditional import NaiveSR, LoASR
from src.metrics.probabilistic import PSR, DSR
from src.metrics.information import DingSunIR, GISR

class ExperimentEngine:
    def __init__(self):
        self.generator = DataGenerator()
        self.metrics = {
            'SR_Naive': NaiveSR(),
            'SR_Lo': LoASR(),
            'PSR': PSR(),
            'DSR': DSR(),
            'IR_DS': DingSunIR(),
            'GISR': GISR()
        }
        
    def get_oracle_score(self, type_name, factor, ret):
        """
        Calculate Sample-Specific Ground Truth Quality.
        This represents the "True Value" of the strategy if we understood the generating process perfectly.
        """
        if type_name == 'Linear':
            # Oracle knows it's linear. Quality is proportional to realized correlation.
            # Scale factor 3.0 to bring correlation (0-1) to SR range (0-3)
            return abs(np.corrcoef(factor, ret)[0,1]) * 3.0
            
        elif type_name == 'NonLinear':
            # Oracle knows y = x^2. Quality is proportional to corr(x^2, y).
            return abs(np.corrcoef(factor**2, ret)[0,1]) * 3.0
            
        elif type_name == 'RegimeShift':
            # Oracle knows regimes? If yes, it's high. If no, it's low.
            # Spec says "Unstable". Usually we want to penalize instability.
            # Let's say True Value is low because of high risk/turnover needed.
            return 0.5
            
        elif type_name == 'Spurious':
            # True Value is 0.
            return 0.0
            
        elif type_name == 'TailRisk':
            # True Value is low (risk adjusted).
            return 0.2
            
        return 0.0
        
    def run(self):
        print("Generating Factor Zoo...")
        zoo = self.generator.generate_zoo()
        results = []
        
        # Pre-calculate Naive SRs for DSR global stats
        print("Pre-calculating statistics for DSR...")
        all_srs = []
        for item in zoo:
            sr = NaiveSR().calculate(item['factor'], item['ret'])
            all_srs.append(sr)
            
        sr_var = np.var(all_srs)
        n_trials = len(zoo)
        
        print(f"Global Pool Stats: N={n_trials}, Var(SR)={sr_var:.4f}")
        print(f"Running metrics on {len(zoo)} strategies...")
        
        for i, item in enumerate(zoo):
            if i % 100 == 0: 
                print(f"Processing {i}/{len(zoo)}...")
            
            f = item['factor']
            r = item['ret']
            type_name = item['type']
            
            row = {
                'id': item['id'],
                'type': type_name,
                'Oracle': self.get_oracle_score(type_name, f, r)
            }
            
            for m_name, metric in self.metrics.items():
                try:
                    val = metric.calculate(f, r, sr_var=sr_var, n_trials=n_trials)
                except Exception as e:
                    # print(f"Error calculating {m_name} for {item['id']}: {e}")
                    val = np.nan
                row[m_name] = val
                
            results.append(row)
            
        return pd.DataFrame(results)
