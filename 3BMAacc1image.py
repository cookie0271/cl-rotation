import numpy as np
import matplotlib.pyplot as plt

# 1. x 轴
x = [0.1, 1, 10, 100, 1000]


# 2. 几条示例曲线（这里是随便造的数据，你换成自己的即可）
y1 = np.array([0.6492,0.6614,0.6152,0.2526,0.2])
y2 = np.array([0.689,0.6796,0.6818,0.6352,0.6111])
y3 = np.array([0.6298,0.615,0.607,0.4668,0.2165])
y4 = np.array([0.6828,0.6742,0.6754,0.6834,0.6166])
y5 = np.array([0.6606,0.6148,0.3060,0.1928,0.2])
y6 = np.array([0.6948,0.7038,0.6848,0.6280,0.6243])
y7 = np.array([0.6164,0.6018,0.4996,0.2790,0.2066])
y8 = np.array([0.6464,0.6394,0.6344,0.63254,0.6101])
ys = [y1, y2, y3, y4, y5, y6, y7, y8]


colors = [
    "#e41a1c",  # 红
    "#377eb8",  # 蓝
    "#4daf4a",  # 绿
    "#984ea3",  # 紫
    "#ff7f00",  # 橙
    "#a65628",  # 棕
    "#f781bf",  # 粉
    "#999999",  # 灰
]

markers = [
    "o",  # 圆点
    "s",  # 正方形
    "^",  # 上三角
    "v",  # 下三角
    "D",  # 菱形
    "P",  # 加号方块
    "X",  # 叉号
    "*",  # 星号
]
labels  = ["SI", "SI+DGR", "EWC", "EWC+DGR", "MAS","MAS+DGR","Rwalk", "Rwalk+DGR"]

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
ax.set_xlabel("Gamma", fontsize=11)
ax.set_ylabel("ACC-Task1", fontsize=11)


# 5. 坐标轴范围 & 刻度
ax.set_xscale('log')                 # 🔑 关键一步：横轴设为 log
ax.set_xlim(0.1, 1000)               # 横轴范围
ax.set_xticks([0.1, 1, 10, 100, 1000])  # 只显示你想要的这些刻度

ax.set_ylim(0, 0.72)

# 可选：如果 x 轴太挤，可以只显示部分
# ax.set_xticks([1, 3, 5, 7, 9])

# 6. 去掉上/右边框，风格更接近论文图
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# 7. 图例（如果你不想要图例，可以注释掉这一行）
ax.legend(fontsize=8, frameon=False, loc="best")

plt.tight_layout()
plt.show()
