# test_find_file.py
import os

# 检查当前目录
current_dir = os.path.dirname(os.path.abspath(__file__))
print(f"当前脚本目录: {current_dir}")
print(f"当前工作目录: {os.getcwd()}")

# 列出所有文件
print("\n当前目录文件:")
for f in os.listdir(current_dir):
    print(f"  {f}")

# 检查 docs 子目录
docs_dir = os.path.join(current_dir, "docs")
if os.path.exists(docs_dir):
    print(f"\ndocs目录文件:")
    for f in os.listdir(docs_dir):
        print(f"  {f}")

# 搜索所有 .md 文件
print("\n搜索所有 .md 文件:")
for root, dirs, files in os.walk(current_dir):
    for f in files:
        if f.endswith('.md'):
            full_path = os.path.join(root, f)
            print(f"  {full_path}")