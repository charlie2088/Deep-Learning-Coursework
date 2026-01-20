import matplotlib

# === 强制使用兼容性后端，防止 PyCharm/VSCode 报错 ===
try:
    matplotlib.use('TkAgg')
except:
    pass

import os
import zipfile
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# 忽略一些版本兼容性的警告
warnings.filterwarnings("ignore")


# ==========================================
# 1. 定义：不依赖 python-docx 读取 docx 的函数
# ==========================================
def read_docx_via_zip(file_path):
    """
    直接使用 zipfile 读取 docx 内部的 document.xml，
    并使用正则去除 XML 标签，提取纯文本。
    """
    try:
        with zipfile.ZipFile(file_path) as zf:
            xml_content = zf.read('word/document.xml').decode('utf-8')
            text = re.sub(r'<[^>]+>', ' ', xml_content)
            return text
    except Exception as e:
        print(f"❌ 读取错误 {file_path}: {e}")
        return ""


# ==========================================
# 2. 定义：数据解析与绘图逻辑
# ==========================================
def process_and_plot(base_dir='./data2b'):
    all_data = []

    # 1. 检查目录
    if not os.path.exists(base_dir):
        print(f"❌ 错误：找不到文件夹 '{base_dir}'。请确认路径。")
        return
    else:
        # 2. 遍历文件
        files = [f for f in os.listdir(base_dir) if f.endswith('.docx') and not f.startswith('~$')]

        print(f"📂 扫描目录: {base_dir}, 发现 {len(files)} 个文件")

        # 正则：匹配 Average Best Accuracy
        pattern = r"Average Best Accuracy:\s*([\d\.]+)"

        for fname in files:
            # 去除后缀得到模型名，例如 "ST-MambaNet.docx" -> "ST-MambaNet"
            model_name = fname.replace('.docx', '')
            file_path = os.path.join(base_dir, fname)

            # 使用 zipfile 提取文本
            text = read_docx_via_zip(file_path)

            # 正则查找
            matches = re.findall(pattern, text)

            if matches:
                acc = float(matches[0])
                all_data.append({
                    'Model': model_name,
                    'Best_Acc': acc
                })
                print(f"  ✅ 解析: {model_name} -> {acc}")
            else:
                print(f"  ⚠️ 跳过: {model_name} (未匹配到数据)")

    # 3. 转换为 DataFrame
    df = pd.DataFrame(all_data)

    if df.empty:
        print("❌ 没有有效数据，无法绘图。")
        return

    # ==========================================
    # 3. 排序逻辑：ST-MambaNet 排第一
    # ==========================================
    # 这里明确指定你的模型名字（文件名去掉 .docx）
    target_model = "ST-MambaNet"

    unique_models = df['Model'].unique().tolist()

    # 构建排序列表：
    # 1. 把目标模型单独拿出来
    # 2. 其他模型按字母排序
    others = [m for m in unique_models if m != target_model]
    others.sort()

    if target_model in unique_models:
        plot_order = [target_model] + others
        print(f"\n📌 成功匹配到主模型: {target_model}，已将其置于首位。")
    else:
        # 如果万一文件名不是这个，就按模糊搜索兜底（防止文件名大小写差异）
        candidates = [m for m in unique_models if "mambanet" in m.lower()]
        if candidates:
            best_guess = candidates[0]
            others_guess = [m for m in unique_models if m != best_guess]
            others_guess.sort()
            plot_order = [best_guess] + others_guess
            print(f"\n⚠️ 未完全匹配 '{target_model}'，但发现了 '{best_guess}'，已将其置于首位。")
        else:
            plot_order = others
            print(f"\n⚠️ 未检测到 {target_model}，将按默认字母顺序排序。")

    # ==========================================
    # 4. 开始绘图
    # ==========================================

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))

    # 绘制柱状图，加入 order 参数
    plot = sns.barplot(
        data=df,
        x='Model',
        y='Best_Acc',
        order=plot_order,  # <--- 应用排序
        palette='viridis',
        hue='Model',
        legend=False
    )

    # --- 细节美化 ---
    # 在柱子上标数值
    for container in plot.containers:
        plot.bar_label(container, fmt='%.4f', padding=3, fontsize=10, fontweight='bold')

    plt.title('Model Performance Comparison (Average Best Accuracy)', fontsize=16, pad=20, fontweight='bold')
    plt.xlabel('Model Name', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)

    max_val = df['Best_Acc'].max()
    plt.ylim(0, max_val * 1.15)
    plt.xticks(rotation=30)
    plt.tight_layout()

    print("📊 正在显示图表...")
    plt.show()


# ==========================================
# 运行主程序
# ==========================================
if __name__ == "__main__":
    process_and_plot('./data2b')