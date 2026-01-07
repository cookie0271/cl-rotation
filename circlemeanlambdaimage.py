import numpy as np
import matplotlib.pyplot as plt

# 1. x 轴：angle = 0, 15, ..., 180
angles = np.arange(0, 181, 15)   # [0, 15, 30, ..., 180]
x = angles


# 2. 几条示例曲线（这里是随便造的数据，你换成自己的即可）
n = len(angles)
y1 = np.array([1,1,1,1,1,1,1,1,1,1,1,1,1])
y2 = np.array([1,5.3,5.64,5.12,5.50,6.21,6.18,6.17,5.84,6.04,6.59,6.49,4.86])
y3 = np.array([1,12.40,13.36,13.77,13.65,13.88,14.03,13.96,14.01,13.95,13.75,13.75,12.88])
y4 = np.array([1,5.79,6.08,6.86,6.47,6.16,6.69,6.30,6.68,6.81,6.77,6.77,7.14])
y5 = np.array([1,10.72,11.45,12.04,12.29,12.11,12.22,12.29,12.37,12.39,12.28,12.00,10.22])


ys = [y1, y2, y3, y4, y5]


colors = [
    "#e41a1c",  # 红
    "#377eb8",  # 蓝
    "#984ea3",  # 紫
    "#a65628",  # 棕
    "#999999",  # 灰
]

markers = [
    "o",  # 圆点
    "s",  # 正方形
    "v",  # 下三角
    "P",  # 加号方块
    "*",  # 星号
]
labels  = ["Baselines", "SI+DGR", "EWC+DGR", "MAS+DGR", "Rwalk+DGR"]

# 3. 画图（小一点的图，类似你发的）
fig, ax = plt.subplots(figsize=(2.5, 2.5))

for y, c, m, lab in zip(ys, colors, markers, labels):
    ax.plot(
        x, y,
        color=c,
        marker=m,
        linewidth=1.5,
        markersize=4,
        label=lab
    )

# 4. 轴标签 & 标题
ax.set_xlabel("Angle", fontsize=11)
ax.set_ylabel("Mean lambda", fontsize=11)


# 5. 坐标轴范围 & 刻度
ax.set_xlim(1, 180)
ax.set_xticks(angles)
ax.set_ylim(0, 15)

# 可选：如果 x 轴太挤，可以只显示部分
# ax.set_xticks([1, 3, 5, 7, 9])

# 6. 去掉上/右边框，风格更接近论文图
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# 7. 图例（如果你不想要图例，可以注释掉这一行）
ax.legend(fontsize=10, frameon=False, loc="upper center",bbox_to_anchor=(0.5, 1.0), ncol=len(labels))

plt.tight_layout()
plt.show()
