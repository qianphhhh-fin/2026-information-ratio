import pandas as pd
import numpy as np
import os
import glob
import warnings

# 忽略 pandas 的一些切片警告
warnings.filterwarnings('ignore')

class ChoiceDataLoader:
    @staticmethod
    def load_and_merge(input_folder, output_file):
        """
        读取文件夹下所有的 Choice 导出数据，清洗并合并为一个大 CSV
        """
        print(f"📂 正在扫描文件夹: {input_folder} ...")
        
        # 匹配文件夹下所有的 .csv 文件
        csv_files = glob.glob(os.path.join(input_folder, "*.csv"))
        
        if not csv_files:
            print(f"❌ 错误：在 {input_folder} 下未找到任何 CSV 文件！")
            print("请确保你解压后的 csv 文件都在这个路径下。")
            return None
            
        print(f"✅ 发现 {len(csv_files)} 个文件，准备开始处理...")
        
        all_df_list = []
        error_files = []
        
        # 进度条计数
        total_files = len(csv_files)
        
        for i, file in enumerate(csv_files):
            try:
                # --- 1. 读取 CSV ---
                # Choice 导出通常是 GBK 编码 (也就是 ANSI)，如果有问题可以尝试 utf-8
                # thousands=',' 是为了自动处理 "2,454.77" 这种带逗号的数字格式
                df = pd.read_csv(file, encoding='gbk', thousands=',')
                
                # --- 2. 检查数据有效性 ---
                if df.empty or '时间' not in df.columns:
                    continue
                    
                # --- 3. 重命名列 (Standardize) ---
                # 映射表：Choice中文列名 -> Alpha101 标准英文名
                rename_map = {
                    '时间': 'Date',
                    '代码': 'Asset',
                    '开盘价(元)': 'Open',
                    '最高价(元)': 'High',
                    '最低价(元)': 'Low',
                    '收盘价(元)': 'Close',
                    '成交量(股)': 'Volume',
                    '成交金额(元)': 'Amount'
                }
                
                # 检查列名是否存在 (防止有些文件列名不一样)
                available_cols = [c for c in rename_map.keys() if c in df.columns]
                if len(available_cols) < 5:
                    print(f"⚠️ 跳过 {os.path.basename(file)}: 缺少核心列")
                    continue
                    
                df = df.rename(columns=rename_map)
                
                # --- 4. 数据清洗 ---
                # 4.1 转换日期
                df['Date'] = pd.to_datetime(df['Date'])
                
                # 4.2 处理停牌 (Volume=0) 和 0成交额
                # Alpha 101 对除零非常敏感，所以必须清洗
                df['Volume'] = pd.to_numeric(df['Volume'], errors='coerce').fillna(0)
                df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce').fillna(0)
                
                # 只保留有成交量的交易日 (剔除停牌)
                df = df[df['Volume'] > 0].copy()
                
                if df.empty:
                    continue

                # --- 5. 计算核心字段: VWAP ---
                # Alpha 101 大量因子依赖 VWAP
                df['VWAP'] = df['Amount'] / df['Volume']
                
                # 确保其他价格列也是 float 类型
                for col in ['Open', 'High', 'Low', 'Close']:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                
                # --- 6. 整理列顺序 ---
                keep_cols = ['Date', 'Asset', 'Open', 'High', 'Low', 'Close', 'Volume', 'Amount', 'VWAP']
                # 确保所有列都存在，不存在的补 NaN
                for c in keep_cols:
                    if c not in df.columns:
                        df[c] = np.nan
                        
                all_df_list.append(df[keep_cols])
                
                # 每处理 100 个文件打印一次进度
                if (i + 1) % 100 == 0:
                    print(f"   [进度] 已处理 {i + 1}/{total_files} 个文件...")
                    
            except Exception as e:
                error_files.append(f"{os.path.basename(file)}: {str(e)}")
                continue

        # --- 7. 合并与保存 ---
        if not all_df_list:
            print("❌ 没有有效数据被加载！")
            return

        print("🔄 正在合并所有股票数据 (这可能需要几秒钟)...")
        panel_df = pd.concat(all_df_list, ignore_index=True)
        
        print("🔄 正在排序 (Date, Asset)...")
        panel_df = panel_df.sort_values(by=['Date', 'Asset'])
        
        # 重置索引
        panel_df = panel_df.reset_index(drop=True)
        
        print(f"💾 正在保存至 {output_file} ...")
        panel_df.to_csv(output_file, index=False, encoding='utf-8-sig') # utf-8-sig 防止Excel打开乱码
        
        print("\n" + "="*50)
        print(f"🎉 处理完成！")
        print(f"📊 最终数据形状: {panel_df.shape}")
        print(f"📅 时间范围: {panel_df['Date'].min()} 至 {panel_df['Date'].max()}")
        print(f"📈 包含股票数: {panel_df['Asset'].nunique()}")
        print(f"📂 文件已保存为: {output_file}")
        print("="*50)
        
        if error_files:
            print(f"\n⚠️ 有 {len(error_files)} 个文件处理出错:")
            for err in error_files[:5]: # 只显示前5个错误
                print(f"   - {err}")

# ==============================================================================
# 使用说明：
# 1. 修改 INPUT_FOLDER 为你存放 Choice CSV 文件的文件夹路径
# 2. 运行脚本，它会生成 'alpha101_data.csv'
# ==============================================================================
if __name__ == "__main__":
    # 请修改这里！指向你解压后的文件夹
    # 例如: INPUT_FOLDER = r"D:\Data\沪深300成分-2018-2025"
    INPUT_FOLDER = r"data" 
    
    # 输出文件名
    OUTPUT_FILE = "alpha101_data.csv"
    
    # 执行
    ChoiceDataLoader.load_and_merge(INPUT_FOLDER, OUTPUT_FILE)