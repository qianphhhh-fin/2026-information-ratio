import sys
import os
import pandas as pd
from src import config
from src.experiment.engine import ExperimentEngine
from src.analysis.report import print_report

def main():
    print(f"Starting GISR Validation Framework...")
    print(f"Configuration: T={config.T}, N_SIM={config.N_SIM_PER_TYPE}, Window={config.ROLLING_WINDOW}")
    
    engine = ExperimentEngine()
    df_results = engine.run()
    
    # Save results
    output_path = 'simulation_results.csv'
    df_results.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")
    
    # Report
    print_report(df_results)

if __name__ == "__main__":
    main()
