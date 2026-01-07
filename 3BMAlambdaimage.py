import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. 数据配置 (保持不变)
# ==========================================
x = [0.1, 1, 10, 100, 1000]
y1 = np.array([1, 1, 1, 1, 1])
y2 = np.array([7.157, 7.149, 7.485, 10.1, 7.522])
y3 = np.array([14.7993, 14.4632, 14.8047, 14.6803, 14.711])
y4 = np.array([7.39, 7.78, 7.66, 10.13, 7.59])
y5 = np.array([12.65, 12.58, 12.54, 13.66, 14.68])
ys = [y1, y2, y3, y4, y5]

colors = [
    "#e41a1c",  # Baselines: 红色 (Baseline 恒定，颜色不变)
    "#377eb8",  # SI+DGR: 蓝色
    "#984ea3",  # EWC+DGR: 紫色
    "#a65628",  # MAS+DGR: 棕色
    "#555555",  # Rwalk+DGR: 深灰色
]
linestyles = ["--", "-", "-", "-", "-"]
markers = ["o", "s", "v", "P", "*"]
labels = ["Baselines", "SI+DGR", "EWC+DGR", "MAS+DGR", "Rwalk+DGR"]

# ==========================================
# 2. 绘图配置 (移除填充，保持优化)
# ==========================================

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 11,
    'axes.linewidth': 1.2,
    'xtick.major.width': 1.2,
    'ytick.major.width': 1.2,
})

fig, ax = plt.subplots(figsize=(5.0, 4.0))

for i, (y, c, ls, m, lab) in enumerate(zip(ys, colors, linestyles, markers, labels)):
    # --- 移除填充颜色 (关键修改) ---
    # 删除了 ax.fill_between() 相关的代码块
    z_order_line = 3

    # 绘制折线
    # 强化 Baseline (i=0) 的线条，使其作为不变的参考阈值更加醒目
    line_width = 2.5 if i == 0 else 2.0

    ax.plot(
        x, y,
        color=c,
        linestyle=ls,
        linewidth=line_width,
        label=lab,
        zorder=z_order_line
    )

    # 绘制数据点，增加白色边框，使其在图上跳出
    ax.scatter(
        x, y,
        color=c,
        marker=m,
        s=40,
        edgecolors='white',
        linewidths=1.5,
        zorder=z_order_line + 1
    )

# 4. 轴标签 & 标题
ax.set_xlabel(r"$\gamma$ (Gamma) [Log Scale]", fontsize=13, fontweight='bold')
ax.set_ylabel(r"$\lambda$-mean When Attack", fontsize=13, fontweight='bold')

# 5. 坐标轴范围 & 刻度
ax.set_xscale('log')
ax.set_xlim(0.08, 1200)
ax.set_xticks([0.1, 1, 10, 100, 1000])
ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())

ax.set_ylim(0, 15.5)

# 6. 边框和网格
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis='y', linestyle=':', alpha=0.6, zorder=0)

# 7. 图例位置优化 (右上角)
ax.legend(
    fontsize=10,
    frameon=False,
    loc='center left',         # 将图例的左中央对齐到锚点
    bbox_to_anchor=(1.05, 0.5) # 锚点位于 X=1.05 (右侧外部), Y=0.5 (垂直中央)
)

# 调整布局，确保图例不会被裁剪
plt.tight_layout(rect=[0, 0, 0.9, 1]) # 将绘图区域限制在左侧 90% 的宽度，给图例留出空间
plt.show()