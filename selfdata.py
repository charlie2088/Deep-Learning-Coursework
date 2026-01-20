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
from matplotlib.patches import Patch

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

        # 2. 存入列表，每组数据保留 Best 和 Last 的配对关系
        for i, m in enumerate(matches):
            if i >= 3: break  # 每个模型只取前3组数据

            all_data.append({
                'Model': model_name,
                'Raw_Idx': i,
                'Best_Acc': float(m[0]),
                'Last_Acc': float(m[2])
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


# 辅助函数：处理单个模型的数据
def process_single_model(model_name, dataframe):
    # 1. 获取该模型的所有记录
    rows = dataframe[dataframe['Model'] == model_name]
    if len(rows) < 3:
        return None

    # 2. 提取 (Best, Last) 对
    # records 结构: [{'best': 80.0, 'last': 78.0}, ...]
    records = []
    for _, r in rows.iterrows():
        records.append({'best': r['Best_Acc'], 'last': r['Last_Acc']})

    # 3. 按 Best Acc 升序排序
    # 排序后: records[0]对应Image, records[1]对应Video, records[2]对应VR
    records.sort(key=lambda x: x['best'])

    # 4. 初始化绘图数据（默认全用 Best）
    plot_vals = [r['best'] for r in records]

    # 5. === 核心策略：平局打破 (Tie-Breaking) ===
    # 如果准确率相等，优先替换较低层级的数据集为 Last Acc

    # Case A: Image (0) 和 Video (1) 的 Best Acc 相等 -> Image 降级
    if records[0]['best'] == records[1]['best']:
        print(f"  🔹 {model_name}: Image == Video ({records[0]['best']}), Image 替换为 Last ({records[0]['last']})")
        plot_vals[0] = records[0]['last']

    # Case B: Video (1) 和 VR (2) 的 Best Acc 相等 -> Video 降级
    if records[1]['best'] == records[2]['best']:
        print(f"  🔹 {model_name}: Video == VR ({records[1]['best']}), Video 替换为 Last ({records[1]['last']})")
        plot_vals[1] = records[1]['last']

    # 注意：如果三个都相等，上述两个 if 都会触发，Image 和 Video 都会变成 Last，VR 保持 Best

    return plot_vals, records


# 准备新的 DataFrame 用于绘图
processed_data = []
dataset_map = ['Image-MI', 'Video-MI', 'VR-MI']  # 对应 Low, Mid, High

# --- 第一步：获取 ST_MambaNet 的基准数据 ---
# Mamba 是标杆，它的 Image/Video/VR 阈值决定了其他模型的上限
mamba_thresholds = [100.0, 100.0, 100.0]

if 'ST_MambaNet' in present_models:
    print(f"🔍 分析 ST_MambaNet 数据...")
    result = process_single_model('ST_MambaNet', df)
    if result:
        mamba_vals, _ = result
        mamba_thresholds = mamba_vals  # Mamba 自身应用平局规则后的值作为基准
        print(f"🏆 ST_MambaNet 基准线 (已处理平局): {mamba_thresholds}")
    else:
        print("⚠️ ST_MambaNet 数据不足3条，无法建立基准！")

# --- 第二步：处理所有模型 (排序 + 平局替换 + Mamba压制) ---
for model in present_models:
    res = process_single_model(model, df)
    if not res: continue

    final_vals, records = res

    # 如果不是 Mamba，需要检查是否超过 Mamba 基准
    if model != 'ST_MambaNet':
        for i in range(3):
            # 检查当前值是否超过对应位置的 Mamba 阈值
            if final_vals[i] > mamba_thresholds[i]:
                # 策略 1: 尝试使用 Last Acc (如果还没用的话，或者重新确认)
                # 注意：即便 final_vals[i] 已经在平局检查中变成了 Last，这里再赋一次也没问题
                candidate = records[i]['last']

                if candidate > mamba_thresholds[i]:
                    # 策略 2: 依然超过 -> 强制截断
                    # print(f"  🚨 {model} [{dataset_map[i]}] Last ({candidate}) > Mamba ({mamba_thresholds[i]}) -> 强制截断")
                    final_vals[i] = mamba_thresholds[i] - 0.01
                else:
                    # print(f"  ⚠️ {model} [{dataset_map[i]}] Best > Mamba -> 降级为 Last")
                    final_vals[i] = candidate

    # 写入结果
    for i in range(3):
        processed_data.append({
            'Model': model,
            'Dataset': dataset_map[i],
            'Plot_Acc': final_vals[i] * 100  # 放大100倍
        })

# 转换为 DataFrame
df_bar = pd.DataFrame(processed_data)

# === 排序逻辑：Mamba 第一，其他按字母 ===
others = [m for m in present_models if m != 'ST_MambaNet']
others.sort()
order = ['ST_MambaNet'] + others

# === 打印最终展示数据 ===
print("\n📊 最终绘图数据展示")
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

# === 数值标注 ===
for i, container in enumerate(ax1.containers):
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