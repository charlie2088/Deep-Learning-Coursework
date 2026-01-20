import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib

# 强制使用 Agg 后端以避免 PyCharm 渲染报错，并确保保存高清图
matplotlib.use('Agg')

# ==========================================
# 1. 数据配置 (基于实验日志硬编码)
# ==========================================
subjects = [f"S{i + 1}" for i in range(9)]

# 最佳准确率 (Best Accuracy) 数据来源：
# [cite_start]ST-MambaNet: [cite: 187, 188, 189, 190, 191, 192, 193, 194, 195]
st_mamba_acc = [0.7656, 0.7179, 0.8031, 0.9750, 0.9812, 0.8500, 0.9187, 0.9375, 0.8719]
# [cite_start]GACL-Net: [cite: 80, 81, 82, 83, 84, 85, 86, 87, 88]
gacl_net_acc = [0.8031, 0.5571, 0.5938, 0.9688, 0.9688, 0.8750, 0.8219, 0.9344, 0.8812]
# [cite_start]LGL-BCI: [cite: 687, 688, 689, 690, 691, 692, 693, 694, 695]
lgl_bci_acc = [0.7875, 0.5750, 0.6469, 0.9594, 0.9969, 0.8156, 0.7906, 0.8812, 0.8063]

# 整合到 DataFrame
data = []
for i in range(9):
    data.append(['ST-MambaNet', subjects[i], st_mamba_acc[i]])
    data.append(['GACL-Net', subjects[i], gacl_net_acc[i]])
    data.append(['LGL-BCI', subjects[i], lgl_bci_acc[i]])

df = pd.DataFrame(data, columns=['Model', 'Subject', 'Accuracy'])

# ==========================================
# 2. 全局风格设置
# ==========================================
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.linewidth'] = 1.5

colors = {"ST-MambaNet": "#004488", "GACL-Net": "#AABBCC", "LGL-BCI": "#DDDDDD"}


# ==========================================
# 3. 绘图：跨被试平均准确率柱状图 (已移除线和星号)
# ==========================================
def draw_bar_comparison():
    plt.figure(figsize=(10, 7))

    # 绘制柱状图，使用 errorbar 代替已弃用的 ci 参数
    ax = sns.barplot(
        x="Model", y="Accuracy", data=df,
        hue="Model", palette=colors,
        capsize=.1, errorbar='sd', alpha=0.9,
        err_kws={'linewidth': 1.5}, legend=False
    )

    # 叠加被试个体的散点分布
    sns.stripplot(x="Model", y="Accuracy", data=df, color=".2",
                  alpha=0.6, jitter=0.2, size=5)

    # 设置 Y 轴范围和标签 (BCI 二分类任务随机水平为 0.5)
    plt.ylim(0.5, 1.0)
    plt.ylabel("Classification Accuracy (%)", fontsize=12)
    plt.xlabel("")
    plt.title("Cross-subject Classification Accuracy Comparison", fontsize=14, pad=20)

    save_path = "Accuracy_No_Significance.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 图表已生成 (无显著性标注)，保存至: {save_path}")


if __name__ == "__main__":
    draw_bar_comparison()