import matplotlib
# 强制使用 TkAgg 后端，避开 PyCharm 插件的 Bug
matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
import numpy as np

# 数据定义
labels = ['Full Model', 'w/o Spatial',
          'Mamba -> LSTM', 'w/o Local-Conv']
values = [0.8690, 0.5360, 0.8283, 0.8236]

# 颜色设计：完整模型深蓝色，消融版本灰色
colors = ['#003366', '#A9A9A9', '#A9A9A9', '#A9A9A9']

plt.figure(figsize=(10, 6))
bars = plt.bar(labels, values, color=colors, edgecolor='black', width=0.6)

# 设置标题与标签
plt.title('Ablation Study: Full Model vs. Variants', fontsize=14, fontweight='bold', pad=20)
plt.ylabel('Accuracy', fontsize=12, fontweight='bold')
plt.ylim(0, 1.0)

# 在柱状图顶部添加数值标注
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
             f'{height:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

# 优化网格线
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.gca().set_axisbelow(True)
plt.tight_layout()

# 保存并显示
plt.savefig('ablation_final_comparison.png', dpi=300)
plt.show()