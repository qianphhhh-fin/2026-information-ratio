import os
import platform

def create_qlib_directory():
    # 1. 获取用户主目录 (跨平台通用)
    # Windows: C:\Users\YourName
    # Linux/Mac: /home/YourName
    home_dir = os.path.expanduser("~")
    
    # 2. 定义目标路径
    # 结构: .qlib -> qlib_data -> cn_data
    target_path = os.path.join(home_dir, ".qlib", "qlib_data", "cn_data")
    
    print(f"🖥️  检测到系统: {platform.system()}")
    print(f"📂 目标路径: {target_path}")
    
    # 3. 创建目录
    try:
        # exist_ok=True 表示如果目录已经存在，不会报错，直接跳过
        os.makedirs(target_path, exist_ok=True)
        print("\n✅ 成功！文件夹已创建。")
        print(f"👉 请将 'qlib_bin.tar.gz' 移动到这里，然后解压。")
        
        # 4. 自动弹出文件夹窗口 (仅限 Windows/Mac，方便你操作)
        if platform.system() == "Windows":
            os.startfile(target_path)
        elif platform.system() == "Darwin": # Mac
            os.system(f"open {target_path}")
            
    except Exception as e:
        print(f"\n❌ 创建失败: {e}")

if __name__ == "__main__":
    create_qlib_directory()