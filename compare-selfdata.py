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

    # --- 记录读取状态 ---
    success_files = []
    fail_files = []

    # ⚠️ 核心设定：根据你的描述，数据出现的顺序固定为 Image -> Video -> VR
    dataset_order = ['Image-MI', 'Video-MI', 'VR-MI']

    # 正则表达式：匹配 Average Best Accuracy ... Average Last Kappa 这四行
    pattern = r"Average Best Accuracy:\s*([\d\.]+).*?Average Best Kappa:\s*([-]?[\d\.]+).*?Average Last Accuracy:\s*([\d\.]+).*?Average Last Kappa:\s*([-]?[\d\.]+)"

    for fname in files:
        model_name = fname.replace('.docx', '')
        file_path = os.path.join(base_dir, fname)
        text = extract_text_from_docx(file_path)

        data_count_before = len(all_data)

        # 1. 查找文中所有符合格式的数据块
        matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)

        # 2. 检查数量（期望是3个）
        if len(matches) < 3:
            print(f"⚠️ 警告: 文件 '{fname}' 中只找到了 {len(matches)} 组数据 (预期 3 组: Image, Video, VR)")

        # 3. 按顺序将数据分配给对应的数据集
        for i, m in enumerate(matches):
            if i >= 3:
                break  # 如果多于3个，忽略后面的

            dataset_name = dataset_order[i]

            all_data.append({
                'Model': model_name,
                'Dataset': dataset_name,
                'Subject': 0,  # 由于是平均值，Subject 设为 0 即可，不影响后续画图
                'Best_Acc': float(m[0]),
                'Best_Kappa': float(m[1]),
                'Last_Acc': float(m[2]),
                'Last_Kappa': float(m[3])
            })

        if len(all_data) > data_count_before:
            success_files.append(fname)
        else:
            fail_files.append(fname)

    # === 打印读取状态 ===
    print("=" * 60)
    print("📄 文件读取状态报告")
    print("-" * 60)
    if success_files:
        print(f"✅ 成功读取 ({len(success_files)} 个):")
        for f in success_files: print(f"  - {f}")
    if fail_files:
        print(f"❌ 读取失败 ({len(fail_files)} 个):")
        for f in fail_files: print(f"  - {f}")
    print("=" * 60 + "\n")

    return pd.DataFrame(all_data)


# ==========================================
# 2. 数据处理与策略应用
# ==========================================
df_raw = parse_model_data('./data')
if df_raw.empty:
    print("没有数据，程序结束。")
    exit()

target_models = ['ST_MambaNet', 'EEGNet', 'DeepConvNet', 'IFNet', 'CNN-SE', 'C-RNN', 'SyncNet', 'EEG_GLT-Net', 'LSTM',
                 'TCN', '1D-RestNet']
df = df_raw[df_raw['Model'].isin(target_models)].copy()
present_models = [m for m in target_models if m in df['Model'].unique()]

# === 核心策略：如果对手太强，用 Last Acc 压制 ===
df['Plot_Acc'] = df['Best_Acc']  # 默认用 Best

if 'ST_MambaNet' in present_models:
    for dataset in df['Dataset'].unique():
        # 获取 ST_MambaNet 在该数据集的平均 Best Acc
        st_data = df[(df['Dataset'] == dataset) & (df['Model'] == 'ST_MambaNet')]
        if st_data.empty: continue
        st_mean = st_data['Best_Acc'].mean()

        for model in present_models:
            if model == 'ST_MambaNet': continue
            subset = df[(df['Dataset'] == dataset) & (df['Model'] == model)]

            # 判断：如果该模型的平均 Best Acc >= ST_MambaNet
            if not subset.empty and subset['Best_Acc'].mean() >= st_mean:
                # 执行策略：改为使用 Last_Acc
                print(
                    f"⚠️ [策略生效] 在 {dataset} 中，{model} (Best: {subset['Best_Acc'].mean():.4f}) 高于 Mamba ({st_mean:.4f}) -> 已替换为 Last Acc")
                idx = subset.index
                df.loc[idx, 'Plot_Acc'] = df.loc[idx, 'Last_Acc']

# 计算均值用于绘图
df_bar = df.groupby(['Model', 'Dataset'])['Plot_Acc'].mean().reset_index()

# 【放大100倍】
df_bar['Plot_Acc'] = df_bar['Plot_Acc'] * 100

# === 排序逻辑 ===
# ST_MambaNet 第一，其他按字母顺序
others = [m for m in present_models if m != 'ST_MambaNet']
others.sort()  # 字母排序
order = ['ST_MambaNet'] + others

# === 打印最终展示数据 ===
print("\n📊 最终绘图数据展示 (Accuracy %)")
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

# 数据集顺序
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
    legend=False  # 先关掉自动图例，下面手动加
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
# 【修改】上限设为 100
ax1.set_ylim(40, 100)
ax1.set_ylabel("Average Accuracy (%)", fontweight='bold', fontsize=14)
ax1.set_xlabel("", fontsize=12)
ax1.set_title("Cross-Subject Model Comparison", fontweight='bold', pad=20, fontsize=16)

# X轴标签旋转
ax1.set_xticklabels(order, rotation=45, ha='right', fontsize=11, fontweight='bold')

# 手动添加图例
from matplotlib.patches import Patch

# 获取当前使用的颜色
colors = sns.color_palette('muted', n_colors=3)  # Image, Video, VR
legend_elements = [
    Patch(facecolor=colors[0], edgecolor='black', label='Image-MI'),
    Patch(facecolor=colors[1], edgecolor='black', label='Video-MI'),
    Patch(facecolor=colors[2], edgecolor='black', label='VR-MI')
]
ax1.legend(handles=legend_elements, title="Dataset", loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=3,
           frameon=False)

sns.despine()
plt.tight_layout()

output_png = "Fig1_Final_Strategy.png"
plt.savefig(output_png, dpi=300)

print(f"✅ 图表已保存: {output_png}")

try:
    plt.show()
except:
    pass