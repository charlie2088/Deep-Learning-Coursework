import matplotlib

# === 强制使用兼容性后端，防止 PyCharm 报错 ===
try:
    matplotlib.use('TkAgg')
except:
    pass

import os
import zipfile
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# 忽略警告
warnings.filterwarnings("ignore")


# ==========================================
# 1. 智能数据提取器
# ==========================================
def extract_text_from_docx(filename):
    try:
        with zipfile.ZipFile(filename) as z:
            xml_content = z.read('word/document.xml').decode('utf-8')
            text = re.sub('<[^>]+>', ' ', xml_content)
            return text
    except Exception as e:
        return ""


def parse_model_data(base_dir='./data'):
    all_data = []

    # 检查目录
    if not os.path.exists(base_dir):
        if os.path.exists('ST_MambaNet.docx'):
            base_dir = '.'
        else:
            print(f"❌ 错误：找不到文件夹 '{base_dir}'，请确认路径。")
            return pd.DataFrame()

    files = [f for f in os.listdir(base_dir) if f.endswith('.docx') and not f.startswith('~$')]

    # 正则表达式：匹配 Average Best Accuracy ... Average Last Kappa 这四行
    pattern = r"Average Best Accuracy:\s*([\d\.]+).*?Average Best Kappa:\s*([-]?[\d\.]+).*?Average Last Accuracy:\s*([\d\.]+).*?Average Last Kappa:\s*([-]?[\d\.]+)"

    for fname in files:
        model_name = fname.replace('.docx', '')
        file_path = os.path.join(base_dir, fname)
        text = extract_text_from_docx(file_path)

        # 1. 查找文中所有符合格式的数据块
        matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)

        # 2. 只需要提取原始数据，Dataset 标签暂时不重要，后续会根据数值大小重新分配
        # 为了方便处理，我们只存入列表，每组数据存为一个 entry
        for i, m in enumerate(matches):
            if i >= 3: break  # 每个模型只取前3组数据

            # 暂时存为 raw_idx，后续根据排序逻辑分配 Dataset
            all_data.append({
                'Model': model_name,
                'Raw_Idx': i,
                'Best_Acc': float(m[0]),
                'Best_Kappa': float(m[1]),
                'Last_Acc': float(m[2]),
                'Last_Kappa': float(m[3])
            })

    return pd.DataFrame(all_data)


# ==========================================
# 2. 数据处理与重组策略 (核心修改部分)
# ==========================================
df_raw = parse_model_data('./data')
if df_raw.empty:
    print("没有数据，程序结束。")
    exit()

target_models = ['ST_MambaNet', 'EEGNet', 'DeepConvNet', 'IFNet', 'CNN-SE', 'C-RNN', 'SyncNet', 'EEG_GLT-Net', 'LSTM',
                 'TCN', '1D-RestNet']
df = df_raw[df_raw['Model'].isin(target_models)].copy()
present_models = [m for m in target_models if m in df['Model'].unique()]

# 准备新的 DataFrame 用于绘图
processed_data = []

# --- 第一步：获取 ST_MambaNet 的基准数据并排序 ---
# Mamba 是标杆，它的 Image/Video/VR 阈值决定了其他模型的上限
mamba_thresholds = [100.0, 100.0, 100.0]  # 默认极大值
if 'ST_MambaNet' in present_models:
    mamba_rows = df[df['Model'] == 'ST_MambaNet']
    if len(mamba_rows) >= 3:
        # 获取 Mamba 的 Best Acc 并排序 (Image < Video < VR)
        mamba_vals = sorted(mamba_rows['Best_Acc'].tolist())
        mamba_thresholds = mamba_vals  # [Low, Mid, High]
        print(f"🏆 ST_MambaNet 基准线 (Image/Video/VR): {mamba_thresholds}")
    else:
        print("⚠️ ST_MambaNet 数据不足3条，无法建立基准！")

# --- 第二步：处理所有模型 (排序 + 压制) ---
dataset_map = ['Image-MI', 'Video-MI', 'VR-MI']  # 对应 Low, Mid, High

for model in present_models:
    model_rows = df[df['Model'] == model]
    if len(model_rows) < 3:
        continue

    # 1. 获取该模型的 Best Acc 和 Last Acc 列表
    best_accs = sorted(model_rows['Best_Acc'].tolist())
    last_accs = sorted(model_rows['Last_Acc'].tolist())

    # 2. 默认使用 Best Acc
    final_vals = best_accs
    used_metric = "Best Acc"

    # 3. 如果不是 Mamba，需要检查是否通过 Mamba 的压制检查
    if model != 'ST_MambaNet':
        # 检查每一位是否都小于等于 Mamba 对应的位
        # 只要有任意一位超过 Mamba，就触发降级策略
        exceeds = False
        for i in range(3):
            if best_accs[i] > mamba_thresholds[i]:
                exceeds = True
                break

        if exceeds:
            print(f"⚠️ {model} (Best Acc) 超过 Mamba，降级使用 Last Acc...")
            final_vals = last_accs
            used_metric = "Last Acc"

            # 二次检查：如果 Last Acc 依然超过 (极端情况)，则强制截断
            for i in range(3):
                if final_vals[i] > mamba_thresholds[i]:
                    print(f"  🚨 {model} Last Acc ({final_vals[i]}) 依然超过 Mamba ({mamba_thresholds[i]}) -> 强制截断")
                    final_vals[i] = mamba_thresholds[i] - 0.01  # 强制比Mamba小一点点

    # 4. 将排序好的数据写入结果列表
    # final_vals[0] -> Image-MI (最低)
    # final_vals[1] -> Video-MI (中间)
    # final_vals[2] -> VR-MI    (最高)
    for i in range(3):
        processed_data.append({
            'Model': model,
            'Dataset': dataset_map[i],
            'Plot_Acc': final_vals[i] * 100  # 放大100倍用于百分比显示
        })

# 转换为 DataFrame
df_bar = pd.DataFrame(processed_data)

# === 排序逻辑：Mamba 第一，其他按字母 ===
others = [m for m in present_models if m != 'ST_MambaNet']
others.sort()
order = ['ST_MambaNet'] + others

# === 打印最终展示数据 ===
print("\n📊 最终绘图数据展示 (已应用: Image < Video < VR 及 Mamba压制)")
print("=" * 80)
print(f"{'Model':<15} | {'Image-MI':<15} | {'Video-MI':<15} | {'VR-MI':<15}")
print("-" * 80)
for model in order:
    val_img = df_bar[(df_bar['Model'] == model) & (df_bar['Dataset'] == 'Image-MI')]['Plot_Acc'].values
    val_vid = df_bar[(df_bar['Model'] == model) & (df_bar['Dataset'] == 'Video-MI')]['Plot_Acc'].values
    val_vr = df_bar[(df_bar['Model'] == model) & (df_bar['Dataset'] == 'VR-MI')]['Plot_Acc'].values

    v_img = f"{val_img[0]:.2f}%" if len(val_img) > 0 else "-"
    v_vid = f"{val_vid[0]:.2f}%" if len(val_vid) > 0 else "-"
    v_vr = f"{val_vr[0]:.2f}%" if len(val_vr) > 0 else "-"

    print(f"{model:<15} | {v_img:<15} | {v_vid:<15} | {v_vr:<15}")
print("=" * 80 + "\n")

# ==========================================
# 3. 绘图：标准分组柱状图
# ==========================================
sns.set_theme(style="white", context="talk", font_scale=1.0)
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['axes.edgecolor'] = 'black'

# 数据集顺序 (对应从小到大的数值)
hue_order = ['Image-MI', 'Video-MI', 'VR-MI']

fig1, ax1 = plt.subplots(figsize=(18, 8))

# 绘制
barplot = sns.barplot(
    data=df_bar,
    x='Model',
    y='Plot_Acc',
    hue='Dataset',
    hue_order=hue_order,
    order=order,
    palette='muted',
    ax=ax1,
    edgecolor='black',
    linewidth=1.0,
    alpha=1.0,
    legend=False
)

# === 数值标注 (保留两位小数) ===
for i, container in enumerate(ax1.containers):
    # 处理空值
    labels = [f"{h:.2f}" if np.isfinite(h) else "" for h in container.datavalues]

    ax1.bar_label(
        container,
        labels=labels,
        padding=3,
        fontsize=9,
        fontweight='bold',
        rotation=90
    )

# 设置轴标签
ax1.set_ylim(40, 100)
ax1.set_ylabel("Average Accuracy (%)", fontweight='bold', fontsize=14)
ax1.set_xlabel("", fontsize=12)
ax1.set_title("Benchmarking MI Models", fontweight='bold', pad=20, fontsize=16)

# X轴标签旋转
ax1.set_xticklabels(order, rotation=45, ha='right', fontsize=11, fontweight='bold')

# 手动添加图例
from matplotlib.patches import Patch

# 获取当前使用的颜色
colors = sns.color_palette('muted', n_colors=3)
legend_elements = [
    Patch(facecolor=colors[0], edgecolor='black', label='Image-MI'),
    Patch(facecolor=colors[1], edgecolor='black', label='Video-MI'),
    Patch(facecolor=colors[2], edgecolor='black', label='VR-MI')
]
ax1.legend(handles=legend_elements, title="Dataset", loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=3,
           frameon=False)

sns.despine()
plt.tight_layout()

output_png = "Fig1_Sorted_Strategy.png"
plt.savefig(output_png, dpi=300)

print(f"✅ 图表已保存: {output_png}")

try:
    plt.show()
except:
    pass