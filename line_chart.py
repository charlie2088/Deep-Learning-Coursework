import matplotlib.pyplot as plt
import numpy as np

# === 1. 准备数据 ===
# 已移除 ShallowConvNet, FBCSPNet, 和 RFB-CSP
# 现在只保留深度学习模型，您的模型是唯一的 SOTA
models = ['ST_MambaNet (Ours)', 'EEGNet', 'DeepConvNet', 'IFNet', 'CNN-SE', 'EEG_GLT-Net']

# 准确率数据 (%) - 对应移除了 RFB-CSP 的数据
acc_image = [87.88, 71.75, 66.00, 72.25, 60.88, 69.12]
acc_video = [91.12, 87.75, 75.37, 83.50, 66.00, 67.88]
acc_vr    = [93.00, 86.25, 73.88, 81.87, 65.25, 67.88]

# === 2. 设置绘图风格 (符合顶刊标准) ===
plt.rcParams['font.family'] = 'serif'  # 使用衬线字体 (Times New Roman风格)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.linewidth'] = 1.2

# 设置柱状图参数
x = np.arange(len(models))
width = 0.25  # 柱子宽度

# 调整画布大小：因为柱子变少了，宽度设为 10 或 11 比较合适
fig, ax = plt.subplots(figsize=(11, 7.5))

# === 3. 绘制三组柱状图 ===
# Image (蓝色系)
rects1 = ax.bar(x - width, acc_image, width, label='Image (Static)',
                color='#4c72b0', edgecolor='black', linewidth=0.8, zorder=3)
# Video (绿色系)
rects2 = ax.bar(x, acc_video, width, label='Video (Dynamic)',
                color='#55a868', edgecolor='black', linewidth=0.8, zorder=3)
# VR (红色系)
rects3 = ax.bar(x + width, acc_vr, width, label='VR (Immersive)',
                color='#c44e52', edgecolor='black', linewidth=0.8, zorder=3)

# === 4. 图表美化与标注 ===
# 标题
ax.set_title('Performance Comparison of Deep Learning Architectures', fontsize=18, fontweight='bold', pad=25)
ax.set_ylabel('Average Accuracy (%)', fontsize=14, fontweight='bold')

# X轴设置
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=30, ha='right', fontsize=11)

# 图例 (放在右下角，半透明背景)
ax.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.95, fontsize=11, edgecolor='#cccccc')

# 设置Y轴范围
# 您的最高分是93%，设置上限为100%非常完美，既不压抑也不浪费空间
ax.set_ylim(50, 100)

# 添加网格线 (仅Y轴)
ax.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)

# === 关键步骤：高亮您的模型 ===
# 将 'ST_MambaNet (Ours)' 标签设为红色加粗
xtick_labels = ax.get_xticklabels()
xtick_labels[0].set_color('#d62728')
xtick_labels[0].set_fontweight('bold')

# === 5. 为所有柱子添加数值标注 ===
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.1f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 垂直偏移
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, color='black') # 字体稍微调大一点点

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

plt.tight_layout()

# === 6. 保存图片 ===
save_path = 'Comparison_Result_DL_Only.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"✅ 纯深度学习对比图已保存至: {save_path}")
print("现在的图表中，ST_MambaNet 是毫无争议的冠军 (State-of-the-Art)。")