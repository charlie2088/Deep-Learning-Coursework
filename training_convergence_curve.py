import matplotlib.pyplot as plt
import numpy as np

# === 1. 数据准备 ===
data = {
    'EEGNet': {'epochs': list(range(1, 51)), 'accs': [57.67, 60.0, 61.63, 63.17, 64.88, 66.21, 66.83, 66.71, 66.42, 66.88, 68.04, 69.29, 68.75, 69.33, 69.79, 69.5, 70.67, 71.08, 70.67, 70.96, 71.75, 73.04, 72.96, 72.38, 72.92, 73.5, 73.63, 74.21, 74.71, 74.79, 74.79, 73.87, 74.37, 74.92, 75.17, 75.75, 75.25, 75.04, 75.75, 75.83, 75.87, 76.17, 76.04, 76.58, 75.92, 76.58, 77.21, 76.42, 76.88, 76.88]},
    'IFNet': {'epochs': [1, 10, 20, 30, 40, 50], 'accs': [55.0, 66.88, 70.38, 72.96, 75.25, 77.5]},
    'ST_MambaNet': {'epochs': [1, 10, 20, 30, 40, 50], 'accs': [52.08, 69.92, 82.12, 85.71, 87.0, 87.67]},
    'CNN-SE': {'epochs': [1, 10, 20, 30, 40, 50], 'accs': [50.71, 53.54, 55.83, 56.75, 59.21, 60.62]},
    'DeepConvNet': {'epochs': [1, 10, 20, 30, 40, 50], 'accs': [59.79, 62.04, 60.92, 59.92, 61.08, 60.54]},
    'EEG_GLT-Net': {'epochs': [1, 10, 20, 30, 40, 50], 'accs': [50.08, 56.54, 58.71, 58.92, 59.21, 59.42]}
}

# === 2. 绘图设置 (顶刊风格) ===
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['legend.fontsize'] = 11

fig, ax = plt.subplots(figsize=(10, 6.5))

# === 3. 绘制线条 ===

# A. 核心模型 ST_MambaNet (主角：红色、粗线、置顶)
ax.plot(data['ST_MambaNet']['epochs'], data['ST_MambaNet']['accs'],
        label='ST_MambaNet (Ours)', color='#d62728', linewidth=3.5, marker='o', markersize=8, zorder=10)

# B. 主要深度学习竞品 (EEGNet, IFNet, DeepConvNet)
ax.plot(data['EEGNet']['epochs'], data['EEGNet']['accs'],
        label='EEGNet', color='#1f77b4', linewidth=2, linestyle='-')
ax.plot(data['IFNet']['epochs'], data['IFNet']['accs'],
        label='IFNet', color='#2ca02c', linewidth=2, linestyle='--', marker='^', markersize=6)
ax.plot(data['DeepConvNet']['epochs'], data['DeepConvNet']['accs'],
        label='DeepConvNet', color='#ff7f0e', linewidth=2, linestyle='--', marker='s', markersize=6)

# C. 陪衬模型
ax.plot(data['CNN-SE']['epochs'], data['CNN-SE']['accs'],
        label='CNN-SE', color='gray', linewidth=1.5, linestyle=':', alpha=0.5)
ax.plot(data['EEG_GLT-Net']['epochs'], data['EEG_GLT-Net']['accs'],
        label='EEG_GLT-Net', color='gray', linewidth=1.5, linestyle=':', alpha=0.5)

# === 4. 标注与美化 ===
ax.set_xlabel('Training Epochs', fontsize=14, fontweight='bold')
ax.set_ylabel('Test Accuracy (%)', fontsize=14, fontweight='bold')
ax.set_title('Training Convergence Analysis\n(Deep Learning Architectures)', fontsize=16, fontweight='bold', pad=15)

# 网格线
ax.grid(True, linestyle='--', alpha=0.5)
ax.set_xlim(0, 52)
# Y轴范围
ax.set_ylim(45, 95)

# # 箭头标注
# ax.annotate('Clear Performance Gap',
#             xy=(45, 87), xytext=(20, 90),
#             arrowprops=dict(facecolor='black', arrowstyle='->', connectionstyle="arc3,rad=.2"),
#             fontsize=11, fontweight='bold', color='#d62728')

# 图例
ax.legend(loc='lower right', ncol=2, frameon=True, facecolor='white', framealpha=0.95, edgecolor='#cccccc')

# === 5. 保存图片 ===
save_path = 'Convergence_Curve_Final.png'
plt.tight_layout()
plt.savefig(save_path, dpi=300)
print(f"✅ 最终版收敛曲线图已保存至: {save_path}")
print("现在的图表中，ST_MambaNet 处于绝对领先地位。")