import pandas as pd
import numpy as np
import time
import warnings
import sys
import os

# Filter warnings
warnings.filterwarnings('ignore')

# Ensure we can import the lib
sys.path.append(os.getcwd())

try:
    from alpha101_lib import Alphas
except ImportError:
    print("❌ Error: 'alpha101_lib.py' not found in current directory.")
    sys.exit(1)

class Alpha101Runner:
    @staticmethod
    def prepare_data(csv_path):
        print(f"📂 Reading data from {csv_path}...")
        try:
            df = pd.read_csv(csv_path)
        except FileNotFoundError:
            print(f"❌ Error: File {csv_path} not found.")
            sys.exit(1)
            
        if 'Date' not in df.columns or 'Asset' not in df.columns:
            print("❌ Error: CSV must contain 'Date' and 'Asset' columns.")
            sys.exit(1)
            
        df['Date'] = pd.to_datetime(df['Date'])
        
        print("🔄 Converting to wide format (Time x Asset)...")
        
        # Standard field mapping
        fields_map = {
            'Open': ['Open', 'open', 'S_DQ_OPEN'],
            'High': ['High', 'high', 'S_DQ_HIGH'],
            'Low': ['Low', 'low', 'S_DQ_LOW'],
            'Close': ['Close', 'close', 'S_DQ_CLOSE'],
            'Volume': ['Volume', 'volume', 'S_DQ_VOLUME'],
            'Amount': ['Amount', 'amount', 'S_DQ_AMOUNT'],
            'VWAP': ['VWAP', 'vwap', 'S_DQ_AVGPRICE', 'S_DQ_VWAP']
        }
        
        data_dict = {}
        
        for std_name, potential_names in fields_map.items():
            found_col = None
            for col in potential_names:
                if col in df.columns:
                    found_col = col
                    break
            
            if found_col:
                # Pivot
                pivot_df = df.pivot(index='Date', columns='Asset', values=found_col)
                # Forward fill then fill 0 (safe for price/volume usually, though 0 price is bad)
                # For prices, 0 is bad, but we handle it.
                pivot_df = pivot_df.ffill()
                data_dict[std_name.lower()] = pivot_df
                print(f"   - {std_name:<6} Matrix: {pivot_df.shape}")
            else:
                print(f"⚠️ Warning: Column for {std_name} not found.")

        # Compute Returns if not present
        if 'close' in data_dict:
            if 'returns' not in data_dict:
                print("   - Computing Returns from Close...")
                data_dict['returns'] = data_dict['close'].pct_change()
        else:
            print("❌ Error: 'Close' price is missing. Cannot compute Alphas.")
            sys.exit(1)

        # Validation check
        if data_dict['close'].isnull().all().all():
            print("❌ Error: All data is NaN.")
            sys.exit(1)
            
        return data_dict

    @staticmethod
    def run_all_alphas(data_container):
        print("\n⚙️ Initializing Alpha Engine...")
        engine = Alphas(data_container)
        
        # Get all alpha methods
        alpha_methods = [m for m in dir(engine) if m.startswith('alpha') and callable(getattr(engine, m))]
        alpha_methods.sort()
        
        results = {}
        report = []
        
        print(f"🚀 Found {len(alpha_methods)} Alpha formulas. Starting batch execution...")
        print("-" * 80)
        print(f"{'Alpha':<15} | {'Status':<10} | {'Time (s)':<10} | {'Notes'}")
        print("-" * 80)
        
        success_count = 0
        fail_count = 0
        skipped_count = 0
        
        total_start_time = time.time()
        
        for method_name in alpha_methods:
            start_time = time.time()
            status = "UNKNOWN"
            note = ""
            
            try:
                # Execute Alpha
                func = getattr(engine, method_name)
                alpha_df = func()
                
                # Check result
                if alpha_df is None:
                    status = "FAIL"
                    note = "Returned None"
                    fail_count += 1
                elif alpha_df.isnull().all().all():
                    status = "SKIPPED"
                    note = "All NaN (Missing Data?)"
                    skipped_count += 1
                else:
                    # Basic Validation
                    if np.isinf(alpha_df).any().any():
                        note = "Contains Inf"
                        # Replace Inf
                        alpha_df = alpha_df.replace([np.inf, -np.inf], np.nan)
                    
                    status = "PASS"
                    success_count += 1
                    results[method_name] = alpha_df
                    
            except Exception as e:
                status = "FAIL"
                note = str(e)
                fail_count += 1
            
            elapsed = time.time() - start_time
            print(f"{method_name:<15} | {status:<10} | {elapsed:<10.4f} | {note}")
            
            report.append({
                'Alpha': method_name,
                'Status': status,
                'Time': elapsed,
                'Note': note
            })

        total_time = time.time() - total_start_time
        
        print("-" * 80)
        print(f"\n✅ Execution Completed in {total_time:.2f} seconds.")
        print(f"   - Success: {success_count}")
        print(f"   - Skipped: {skipped_count} (Missing Data/Ind/Cap)")
        print(f"   - Failed:  {fail_count}")
        
        if fail_count > 0:
            print("\n❌ Failed Alphas:")
            for item in report:
                if item['Status'] == 'FAIL':
                    print(f"   - {item['Alpha']}: {item['Note']}")
                    
        return results, report

def generate_report(report_data, output_file="alpha_validation_report.txt"):
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("Alpha 101 Validation Report\n")
        f.write("===========================\n\n")
        f.write(f"Date: {pd.Timestamp.now()}\n\n")
        f.write(f"{'Alpha':<15} | {'Status':<10} | {'Time (s)':<10} | {'Note'}\n")
        f.write("-" * 80 + "\n")
        
        for item in report_data:
            f.write(f"{item['Alpha']:<15} | {item['Status']:<10} | {item['Time']:<10.4f} | {item['Note']}\n")
            
    print(f"\n📄 Report saved to {output_file}")

if __name__ == "__main__":
    data_file = "alpha101_data.csv"
    
    # 1. Prepare Data
    data = Alpha101Runner.prepare_data(data_file)
    
    # 2. Run Alphas
    alpha_results, report_data = Alpha101Runner.run_all_alphas(data)
    
    # 3. Generate Report
    generate_report(report_data)
    
    # 4. Optional: Save first few alphas to verify
    # if 'alpha001' in alpha_results:
    #     alpha_results['alpha001'].to_csv("alpha001_output.csv")
