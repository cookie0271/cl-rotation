import numpy as np
import matplotlib.pyplot as plt

# 1. 准备一些假数据（真实使用时换成你自己的数据）
labels = [
    "SI", "SI+DGR", "EWC", "EWC+DGR", "MAS",
    "MAS+DGR", "Rwalk", "Rwalk"
]
n_methods = len(labels)

# 每个方法有若干个点，这里随便生成
rng = np.random.default_rng(0)
ys = [
    np.array([1.03,0.80,0.92,1.01,0.94,0.80,1.01,0.92,0.96,0.80 ]), # SI
    np.array([1.41,1.11,1.16,1.32,1.43,1.20,1.25,1.18,1.21,1.17 ]), # SI+DGR
    np.array([0.82,0.88,1.01,0.97,0.82,0.72,0.78,0.73,0.77,0.69 ]), # EWC
    np.array([1.26,1.07,1.12,1.25,1.32,1.10,1.18,1.10,1.14,1.01 ]), # EWC+DGR
    np.array([1.08,0.88,1.01,1.02,0.96,0.81,1.08,0.89,1.10,0.89 ]), # MAS
    np.array([3.16,2.04,3.41,3.70,4.57,3.30,3.18,2.93,3.69,3.16 ]), # MAS+DGR
    np.array([0.59,0.75,0.62,0.58,0.50,0.47,0.58,0.60,0.62,0.58 ]), # Rwalk
    np.array([1.11,0.96,1.01,1.08,1.06,1.00,1.11,1.08,0.99,1.06 ]), # Rwalk+DGR

]

# 每个方法一个颜色
colors = [
    "#ff007f", "#00aa00", "#ff6600", "#aa00ff", "#00aaaa",
    "#ff0000", "#ffaa00", "#ff7700"
]

# 2. 画图
fig, ax = plt.subplots(figsize=(2.2, 3))  # 尺寸可以根据需要调整

x_positions = np.arange(n_methods)

for i, (y_vals, c) in enumerate(zip(ys, colors)):
    # x 固定在某个类别位置
    x_vals = np.full_like(y_vals, x_positions[i], dtype=float)
    ax.scatter(
        x_vals, y_vals,
        s=20,        # 点大小
        color=c,
        alpha=0.4,   # 半透明，类似你图里的效果
    )

# 3. 参考线 y=0
ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)

# 4. 标题和坐标轴
ax.set_ylabel( r'$\frac{\mathrm{Acc}(\mathrm{Task}\ 1)}{\mathrm{AvgAcc}(\mathrm{Tasks}\ 2-10)}$', fontsize=11)

# 5. x 轴使用类别标签，并旋转
ax.set_xticks(x_positions)
ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=9)

# 6. 给每个 x 轴标签单独上色
for tick_label, c in zip(ax.get_xticklabels(), colors):
    tick_label.set_color(c)

# 7. 一些美化（可选）
ax.set_xlim(-0.5, n_methods - 0.5)
ax.set_ylim(0, 3.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.show()
