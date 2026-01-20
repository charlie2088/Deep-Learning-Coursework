import matplotlib
# 强制使用兼容性更好的 TkAgg 后端
matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import re

# === 1. 数据准备 (Data Preparation) ===
# 模拟从文档读取的数据字典 (Simulated content from your docx files)
file_contents = {
    "SyncNet": {"Acc": 80.30, "Params_M": 0.0068, "Time_s": 0.0498},
    "IFNet": {"Acc": 81.45, "Params_M": 0.0038, "Time_s": 0.0398},
    "CNN-SE": {"Acc": 62.14, "Params_M": 0.0010, "Time_s": 0.0285},
    "C-RNN": {"Acc": 67.05, "Params_M": 0.0592, "Time_s": 0.0684},
    "EEG-GLT-Net": {"Acc": 57.23, "Params_M": 1.7468, "Time_s": 0.1044},
    "TCN": {"Acc": 76.08, "Params_M": 0.0152, "Time_s": 0.5723},
    "ST-MambaNet": {"Acc": 86.90, "Params_M": 0.0052, "Time_s": 0.1459},  # 你的模型
    "DeepConvNet": {"Acc": 79.81, "Params_M": 0.2654, "Time_s": 0.0603},
    "LSTM": {"Acc": 57.55, "Params_M": 0.0511, "Time_s": 0.0893},
    "EEGNet": {"Acc": 83.34, "Params_M": 0.0062, "Time_s": 0.0368}
}

# 转换为 DataFrame
data = []
for model, metrics in file_contents.items():
    data.append({
        'Model': model,
        'Accuracy': metrics['Acc'],
        'Parameters (M)': metrics['Params_M'],
        'Time (s)': metrics['Time_s'],
        'Type': 'Ours' if 'Mamba' in model else 'Others'
    })
df = pd.DataFrame(data)

# === 2. 绘图 (Plotting) ===
sns.set_theme(style="whitegrid", context="talk", font_scale=1.1)
plt.rcParams['font.family'] = 'Arial'  # 设置专业字体 (如 Arial 或 Times New Roman)

fig, ax = plt.subplots(figsize=(14, 10))

# 绘制散点图 (Bubble Chart)
# size 控制气泡大小，sizes 控制最小和最大气泡的显示范围
scatter = sns.scatterplot(
    data=df,
    x='Time (s)',
    y='Accuracy',
    size='Parameters (M)',
    sizes=(150, 2500),  # 调整气泡大小范围以确保可见性
    hue='Type',
    palette={'Ours': '#FF0000', 'Others': '#4A90E2'},  # 红色突出你的模型
    alpha=0.75,
    edgecolor='black',
    linewidth=1.2,
    ax=ax,
    legend=False  # 手动添加图例
)

# === 3. 添加标签 (Annotations) ===
for i, row in df.iterrows():
    label = f"{row['Model']}\n({row['Parameters (M)']:.4f}M)"

    # 对 ST-MambaNet 进行特殊处理 (加粗、红色字体)
    weight = 'bold' if row['Model'] == 'ST-MambaNet' else 'normal'
    color = '#D90000' if row['Model'] == 'ST-MambaNet' else '#333333'

    # 自动调整标签位置防止重叠 (简单的微调逻辑)
    xytext = (0, 12)
    if row['Model'] == 'EEG-GLT-Net':
        xytext = (0, -45)  # 大气泡，标签下移
    elif row['Model'] == 'TCN':
        xytext = (-15, 0)  # 最右侧，标签左移

    ax.annotate(
        label,
        (row['Time (s)'], row['Accuracy']),
        xytext=xytext,
        textcoords='offset points',
        ha='center',
        va='bottom',
        fontsize=10,
        fontweight=weight,
        color=color,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.6)
    )

# === 4. 美化图表 (Decoration) ===
ax.set_ylabel("Average Accuracy (%)", fontweight='bold', fontsize=14)
ax.set_xlabel("Inference Time per Epoch (s) [Efficiency]", fontweight='bold', fontsize=14)
ax.set_title("Model Comparison: Accuracy vs. Efficiency vs. Size", fontweight='bold', fontsize=16, pad=20)

# 设置坐标轴范围 (根据数据微调)
ax.set_ylim(55, 90)
ax.set_xlim(-0.02, 0.65)

# 自定义图例
from matplotlib.lines import Line2D

legend_elements = [
    Line2D([0], [0], marker='o', color='w', label='ST-MambaNet (Ours)', markerfacecolor='#FF0000', markersize=15,
           markeredgecolor='black'),
    Line2D([0], [0], marker='o', color='w', label='Comparison Models', markerfacecolor='#4A90E2', markersize=15,
           markeredgecolor='black'),
    Line2D([0], [0], marker='o', color='w', label='Bubble Size $\propto$ Params', markerfacecolor='gray', markersize=10,
           markeredgecolor='black', alpha=0.5),
]
ax.legend(handles=legend_elements, loc='lower right', frameon=True, fontsize=12)

plt.tight_layout()
plt.show()