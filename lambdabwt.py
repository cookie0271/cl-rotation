import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline

# ==========================================
# 1. 数据输入区域
# ==========================================

# 原始角度点 (0 到 180)
angles_degree = np.array([0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180])

# 数据字典
# 'values': 对应的 Lambda 值
# 'color': 线条颜色
# 'style': 线型 ('-' 实线, '--' 虚线)
# 'alpha': 填充颜色的透明度 (0.0 到 1.0)
DATA_INPUT = {
    # --- Baseline (恒定为 1) ---
    "Baseline": {
        "values": np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        "color": "#e74c3c",  # 红色
        "style": "--",  # 虚线表示它是基准
        "width": 2.0,
        "fill_alpha": 0.0  # Baseline 不填充，保持干净
    },

    # --- DGR 算法 (迅速增大) ---
    "SI + DGR": {
        # 模拟你图中的数据：先迅速升到 5-6 左右，然后波动
        "values": np.array([1,5.3,5.64,5.12,5.50,6.21,6.18,6.17,5.84,6.04,6.59,6.49,4.86]),
        "color": "#3498db",  # 蓝色
        "style": "-",
        "width": 2.5,
        "fill_alpha": 0.1  # 淡淡的填充
    },

    "EWC + DGR": {
        # 模拟你图中的紫色线：迅速升到 14 左右
        "values": np.array([1,12.40,13.36,13.77,13.65,13.88,14.03,13.96,14.01,13.95,13.75,13.75,12.88]),
        "color": "#9b59b6",  # 紫色
        "style": "-",
        "width": 2.5,
        "fill_alpha": 0.1
    },

    "MAS + DGR": {
        # 模拟棕色线
        "values": np.array([1,5.79,6.08,6.86,6.47,6.16,6.69,6.30,6.68,6.81,6.77,6.77,7.14]),
        "color": "#d35400",  # 深橙/棕色
        "style": "-",
        "width": 2.5,
        "fill_alpha": 0.1
    },

    "Rwalk + DGR": {
        # 模拟灰色线
        "values": np.array([1,10.72,11.45,12.04,12.29,12.11,12.22,12.29,12.37,12.39,12.28,12.00,10.22]),
        "color": "#7f8c8d",  # 灰色
        "style": "-",
        "width": 2.5,
        "fill_alpha": 0.1
    }
}

# ==========================================
# 2. 绘图配置
# ==========================================

# 你的数据最大值大约是 14，设置一个稍大的半径上限，让图不顶格
Y_MAX_LIMIT = 15
# 设置中心空洞的大小 (负值越大，空洞越大，形成甜甜圈形状)
# 这能防止 Baseline 缩成一个点，让 Baseline 变成一条明显的内弧线
R_OFFSET = -2

ENABLE_SMOOTHING = True


# ==========================================
# 3. 绘图逻辑
# ==========================================

def smooth_polar(angles, values, num_points=300):
    """极坐标下的平滑处理"""
    if not ENABLE_SMOOTHING:
        return np.deg2rad(angles), values

    # 转换为弧度
    radians = np.deg2rad(angles)

    # 创建插值函数
    # k=3 是三次样条插值
    spl = make_interp_spline(radians, values, k=3)

    radians_smooth = np.linspace(radians.min(), radians.max(), num_points)
    values_smooth = spl(radians_smooth)

    # 防止插值出现负数（物理上 Lambda 不应为负）
    values_smooth = np.maximum(values_smooth, 0)

    return radians_smooth, values_smooth


def plot_semicircle():
    # 创建极坐标子图
    fig, ax = plt.subplots(figsize=(10, 7), subplot_kw={'projection': 'polar'})

    # --- 关键设置：限制为半圆 ---
    ax.set_thetamin(0)
    ax.set_thetamax(180)

    # 设置 0 度在右边，180 度在左边，逆时针旋转 (像量角器一样)
    ax.set_theta_zero_location("E")  # E = East (Right)

    # 设置 Y 轴范围 (半径)
    # 注意：这里结合了 R_OFFSET 来制造空心效果
    ax.set_ylim(bottom=R_OFFSET, top=Y_MAX_LIMIT)

    r_grids = [1, 5, 10, 15]
    ax.set_rgrids(r_grids)
    # 为同心圆刻度添加标签
    ax.set_yticklabels([f'{int(r)}' if r != 1 else f'{int(r)} (Baseline)' for r in r_grids],
                       fontsize=10, color='gray', ha='center', va='center', rotation=0)

    ax.grid(True, color='gray', linestyle=':', alpha=0.4)

    # --- 绘制数据 ---
    for label, data in DATA_INPUT.items():
        vals = data['values']

        # 平滑处理
        theta, r = smooth_polar(angles_degree, vals)

        # 绘图
        # 注意：实际绘制时，半径 = 数据值
        ax.plot(theta, r, label=label,
                color=data['color'],
                linestyle=data['style'],
                linewidth=data['width'])

        # 填充颜色 (体现"体量"感)
        if data['fill_alpha'] > 0:
            # fill_between 在极坐标下填充到圆心(或 R_OFFSET)
            ax.fill_between(theta, R_OFFSET, r, color=data['color'], alpha=data['fill_alpha'])

    # --- 美化 ---

    # 设置 X 轴刻度 (角度)
    # 也就是半圆边缘的数字
    xticks = np.arange(0, 181, 30)
    ax.set_xticks(np.deg2rad(xticks))
    ax.set_xticklabels([f"{x}°" for x in xticks], fontsize=12, fontweight='bold')

    # 添加 Y 轴含义的标签 (手动放置)
    # 放在 90 度方向的最顶端
    # ax.text(np.deg2rad(90), Y_MAX_LIMIT + 2, "Mean Lambda Value",
    #        ha='center', va='bottom', fontsize=14, fontweight='bold')

    # 2. 使用 ax.set_title 作为新的标题，并调整其位置，让它靠近图形
    # pad=10 将标题拉近图形主体
    ax.set_title("Mean Lambda Value",
                 va='bottom',
                 fontsize=14,
                 fontweight='bold',
                 pad=10)


    # 添加图例
    # 将图例放在图的下方，避免遮挡半圆
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.0),
              ncol=3, frameon=False, fontsize=11)

    # 调整布局
    plt.tight_layout(rect=[0, 0, 1, 0.9])

    # 保存
    plt.savefig('lambda_semicircle_plot.png', dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    plot_semicircle()