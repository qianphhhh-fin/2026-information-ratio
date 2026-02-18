import os

target_dir = "tex/tab"
if not os.path.exists(target_dir):
    print(f"Directory not found: {target_dir}")
    exit(1)

files = [f for f in os.listdir(target_dir) if f.endswith(".tex")]

for filename in files:
    filepath = os.path.join(target_dir, filename)
    print(f"Processing {filepath}...")
    
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    
    # Replace _ with \_ but avoid replacing already escaped \_
    # A safe way is to split by \_ to protect them, but here we assume no \_ exists yet or we just do a naive replace if it looks unescaped.
    # Actually, pandas to_latex might escape some things? No, usually not index/headers.
    
    # We want to replace `_` that is NOT preceded by `\`
    # But python's re lookbehind requires fixed width.
    # Simpler: replace `_` with `\_` globally, assuming no existing `\_`.
    # Since I just regenerated them, they shouldn't have `\_`.
    
    if "_" in content:
        # Check if already escaped (heuristic)
        if "mad_robust" in content:
             new_content = content.replace("_", "\\_")
             with open(filepath, "w", encoding="utf-8") as f:
                f.write(new_content)
             print(f"  Fixed underscores in {filename}")
        elif "IC_OOS" in content:
             new_content = content.replace("_", "\\_")
             with open(filepath, "w", encoding="utf-8") as f:
                f.write(new_content)
             print(f"  Fixed underscores in {filename}")
        else:
             # General fallback
             new_content = content.replace("_", "\\_")
             with open(filepath, "w", encoding="utf-8") as f:
                f.write(new_content)
             print(f"  Fixed underscores in {filename} (General)")
    else:
        print("  No underscores found.")
