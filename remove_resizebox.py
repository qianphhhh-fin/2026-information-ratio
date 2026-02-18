import re
import os

file_path = r'tex/ir.tex'

with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

# Regex to find resizebox wrapping an input
# Pattern: \resizebox{...}{!}{ \input{...} }
# We capture the input command.
pattern = r'\\resizebox\{[^}]+\}\{!\}\{\s*(\\input\{[^}]+\})\s*\}'

# Replace with just the captured input command
# re.sub will replace all occurrences
new_content = re.sub(pattern, r'\1', content, flags=re.DOTALL)

with open(file_path, 'w', encoding='utf-8') as f:
    f.write(new_content)

print("Removed resizebox wrappers from tables.")
