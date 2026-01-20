import matplotlib

# 强制使用兼容性更好的 TkAgg 后端
matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from matplotlib.lines import Line2D

# === 1. 数据准备 (Data Preparation) ===
file_contents = {
    "SyncNet": {"Acc": 80.30, "Params_M": 0.0068, "Time_s": 0.0498},
    "IFNet": {"Acc": 81.45, "Params_M": 0.0038, "Time_s": 0.0398},
    "CNN-SE": {"Acc": 62.14, "Params_M": 0.0010, "Time_s": 0.0285},
    "C-RNN": {"Acc": 67.05, "Params_M": 0.0592, "Time_s": 0.0684},
    "EEG-GLT-Net": {"Acc": 57.23, "Params_M": 1.7468, "Time_s": 0.1044},
    "TCN": {"Acc": 76.08, "Params_M": 0.0152, "Time_s": 0.5723},
    "ST-MambaNet": {"Acc": 86.90, "Params_M": 0.0052, "Time_s": 0.0150},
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

# === 2. 筛选数据与颜色配置 ===
# 只保留在 X 轴范围内的模型
x_limit = 0.15
df_plot = df[df['Time (s)'] <= x_limit].copy()
visible_models = df_plot['Model'].unique()

# 颜色配置：Mamba 为红色，其他使用 tab10 调色板（剔除红色）
base_colors = list(sns.color_palette("tab10", n_colors=10))
base_colors.pop(3)  # 移除红色，留给 Mamba

palette = {}
color_idx = 0
for model in visible_models:
    if model == 'ST-MambaNet':
        palette[model] = '#FF0000'  # 鲜红色
    else:
        palette[model] = base_colors[color_idx]
        color_idx += 1

# === 3. 绘图 (Plotting) ===
sns.set_theme(style="whitegrid", context="talk", font_scale=1.1)
plt.rcParams['font.family'] = 'Arial'

fig, ax = plt.subplots(figsize=(14, 10))

scatter = sns.scatterplot(
    data=df_plot,
    x='Time (s)',
    y='Accuracy',
    size='Parameters (M)',
    sizes=(150, 2500),
    hue='Model',
    palette=palette,
    alpha=0.85,
    edgecolor='black',
    linewidth=1.2,
    ax=ax,
    legend=False
)

# === 4. 添加标签 (Annotations) ===
for i, row in df_plot.iterrows():
    label = f"{row['Model']}\n({row['Parameters (M)']:.4f}M)"
    weight = 'bold' if row['Model'] == 'ST-MambaNet' else 'normal'
    text_color = '#D90000' if row['Model'] == 'ST-MambaNet' else '#333333'

    # 位置微调
    xytext = (0, 15)
    if row['Model'] == 'ST-MambaNet':
        xytext = (60, 10)
    elif row['Model'] == 'EEG-GLT-Net':
        xytext = (0, -45)
    elif row['Model'] == 'CNN-SE':
        xytext = (0, -35)

    ax.annotate(
        label,
        (row['Time (s)'], row['Accuracy']),
        xytext=xytext,
        textcoords='offset points',
        ha='center',
        va='bottom',
        fontsize=11 if row['Model'] == 'ST-MambaNet' else 10,
        fontweight=weight,
        color=text_color,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.6)
    )

# === 5. 美化图表 ===
ax.set_ylabel("Average Accuracy (%)", fontweight='bold', fontsize=14)
ax.set_xlabel("Inference Time per Epoch (s) [Efficiency]", fontweight='bold', fontsize=14)
ax.set_title("Model Comparison: High Performance & High Efficiency", fontweight='bold', fontsize=16, pad=20)

ax.set_ylim(55, 90)
ax.set_xlim(0.0, x_limit)

# === 6. 添加右下角图例 ===
legend_handles = []

# 排序：ST-MambaNet 在第一位，其他按字母顺序
others = [m for m in visible_models if m != 'ST-MambaNet']
others.sort()
sorted_models = ['ST-MambaNet'] + others

for model in sorted_models:
    color = palette[model]
    label_text = model
    if model == 'ST-MambaNet':
        label_text = model + ' (Ours)'

    legend_handles.append(
        Line2D([0], [0], marker='o', color='w', label=label_text,
               markerfacecolor=color, markersize=10, markeredgecolor='black')
    )

# 添加气泡大小说明
legend_handles.append(
    Line2D([0], [0], marker='o', color='w', label='Bubble Size $\propto$ Params',
           markerfacecolor='gray', markersize=8, markeredgecolor='black', alpha=0.5)
)

ax.legend(handles=legend_handles, loc='lower right', frameon=True, fontsize=10, title="Models")

plt.tight_layout()

# === 7. 保存并显示 (Save and Show) ===
# 必须在 show() 之前调用 savefig，否则 show() 之后会清空画布导致保存为空白
save_filename = 'ST_MambaNet_pop.png'
plt.savefig(save_filename, dpi=300, bbox_inches='tight')
print(f"图片已成功保存为: {save_filename}")

plt.show()