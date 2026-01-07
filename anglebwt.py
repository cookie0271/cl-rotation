import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline

# ==========================================
# 1. 配置区域：在这里输入你的真实数据
# ==========================================

# 假设 X 轴是 Angle，从 0 到 180，每隔 15 度一个点
angles = np.arange(0, 181, 15)
# 数据结构说明：
# 每个 Key 代表一个算法的名字（将显示在子图标题中）
# 'base_mean': Baseline 的均值
# 'base_std':  Baseline 的方差/标准差
# 'dgr_mean':  加入 DGR 后的均值
# 'dgr_std':   加入 DGR 后的方差/标准差
# 注意：数据的长度必须与 angles 的长度一致

DATA_INPUT = {
    "SI": {
        "base_mean": np.array([0.0069,-0.027,-0.097,-0.1637,-0.2165,-0.2606,-0.2833,-0.2846, -0.2937,-0.2530,-0.2402,-0.2274,-0.2561]),
        "base_std": np.array([0.000169, 0.000183, 0.000175, 0.000192, 0.000164, 0.000187, 0.000178, 0.000171, 0.000190, 0.000167, 0.000181, 0.000173, 0.000186]),
        "dgr_mean": np.array([0.0072,-0.0223,-0.075,-0.1096,-0.1782,-0.2134,-0.2726,-0.2267, -0.2256,-0.2205,-0.1994,-0.2074,-0.2024]),  # DGR 表现更好（BWT更小）
        "dgr_std": np.array([0.000165, 0.000182, 0.000171, 0.000190, 0.000161, 0.000186, 0.000178, 0.000174, 0.000188, 0.000168, 0.000180, 0.000173, 0.000189]),
        "color": "#1f77b4"  # 蓝色系
    },
    "EWC": {
        "base_mean": np.array([0.0041,-0.0475,-0.1344,-0.1711,-0.2438,-0.272,-0.3015,-0.2836, -0.3124,-0.2869,-0.2544,-0.249,-0.2812]),
        "base_std": np.array([0.000201, 0.000223, 0.000210, 0.000235, 0.000197, 0.000228, 0.000214, 0.000206, 0.000232, 0.000199, 0.000221, 0.000212, 0.000230]),
        "dgr_mean": np.array([0.0034,-0.0379,-0.1173,-0.1584,-0.241,-0.2532,-0.29,-0.2694,-0.284,-0.2828,-0.2507,-0.244,-0.2615]),
        "dgr_std": np.array([0.000287, 0.000315, 0.000296, 0.000321, 0.000283, 0.000318, 0.000301, 0.000292, 0.000324, 0.000289, 0.000311, 0.000299, 0.000313]),
        "color": "#2ca02c"  # 绿色系
    },
    "MAS": {
        "base_mean": np.array([0.0034,-0.019,-0.0899,-0.1353,-0.1949,-0.1852,-0.2643,-0.2422, -0.2485,-0.1837,-0.206,-0.204,-0.2339]),
        "base_std": np.array([0.000498, 0.000532, 0.000509, 0.000541, 0.000492, 0.000537, 0.000516, 0.000504, 0.000545, 0.000495, 0.000528, 0.000512, 0.000530]),
        "dgr_mean": np.array([0.0038,-0.0166,-0.0791,-0.1296,-0.167,-0.1761,-0.2343,-0.1954, -0.2193,-0.1909,-0.1852,-0.1684,-0.2151]),
        "dgr_std": np.array([0.000399, 0.000432, 0.000411, 0.000440, 0.000393, 0.000436, 0.000417, 0.000405, 0.000443, 0.000396, 0.000427, 0.000414, 0.000429]),
        "color": "#ff7f0e"  # 橙色系
    },
    "Rwalk": {
        "base_mean": np.array([0.0035,-0.0171,-0.0945,-0.1841,-0.2523,-0.2998,-0.3118,-0.3309, -0.3522,-0.3639,-0.2235,-0.2742,-0.2812]),
        "base_std": np.array([0.000148, 0.000173, 0.000157, 0.000179, 0.000144, 0.000176, 0.000162, 0.000153, 0.000182, 0.000149, 0.000170, 0.000160, 0.000175]),
        "dgr_mean": np.array([0.0072,0.0036,-0.085,-0.167,-0.2067,-0.2439,-0.3077,-0.3258, -0.3241,-0.3469,-0.2221,-0.253,-0.2375]),
        "dgr_std": np.array([0.000131, 0.000154, 0.000140, 0.000159, 0.000127, 0.000156, 0.000143, 0.000136, 0.000162, 0.000132, 0.000151, 0.000142, 0.000155]),
        "color": "#9467bd"  # 紫色系
    }
}

std_magnification_factor = 50  # 尝试 50 或 100，根据视觉效果调整

for algo_name, data in DATA_INPUT.items():
    data['base_std'] = data['base_std'] * std_magnification_factor
    data['dgr_std'] = data['dgr_std'] * std_magnification_factor

# ==========================================
# 2. 绘图设置：顶刊风格参数
# ==========================================

# 是否启用平滑曲线（拟合）？ True=平滑, False=折线
ENABLE_SMOOTHING = True

# 设置全局字体和样式
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],  # 优先使用 Arial
    'font.size': 12,
    'axes.linewidth': 1.5,  # 坐标轴线宽
    'xtick.major.width': 1.5,
    'ytick.major.width': 1.5,
    'axes.spines.top': False,  # 隐藏上边框
    'axes.spines.right': False  # 隐藏右边框
})


def smooth_line(x, y, x_new):
    """使用 B-Spline 进行平滑处理"""
    if not ENABLE_SMOOTHING:
        return x, y
    # k=3 代表三次样条插值，如果点太少(比如少于4个)需要改小 k 值
    k_val = 3 if len(x) > 3 else 2
    spl = make_interp_spline(x, y, k=k_val)
    y_smooth = spl(x_new)
    return x_new, y_smooth


# ==========================================
# 3. 绘图逻辑
# ==========================================

def plot_facet_grid():
    # 创建 2x2 的画布，共享 X 和 Y 轴
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
    axes = axes.flatten()  # 将 2x2 矩阵展平方便遍历

    # 用于平滑插值的 X 轴点
    angles_smooth = np.linspace(angles.min(), angles.max(), 300)

    for i, (algo_name, data) in enumerate(DATA_INPUT.items()):
        ax = axes[i]
        theme_color = data['color']

        # --- 提取数据 ---
        base_mean = data['base_mean']
        base_std = data['base_std']
        dgr_mean = data['dgr_mean']
        dgr_std = data['dgr_std']

        # --- 绘制 Baseline (虚线 + 浅色带) ---
        # 平滑处理
        x_base, y_base = smooth_line(angles, base_mean, angles_smooth)
        # 误差带平滑处理 (上下界)
        _, y_base_upper = smooth_line(angles, base_mean + base_std, angles_smooth)
        _, y_base_lower = smooth_line(angles, base_mean - base_std, angles_smooth)

        ax.plot(x_base, y_base, linestyle='--', color='gray', linewidth=2, label='Baseline')
        ax.fill_between(x_base, y_base_lower, y_base_upper, color='gray', alpha=0.2)

        # --- 绘制 DGR (实线 + 主题色带) ---
        # 平滑处理
        x_dgr, y_dgr = smooth_line(angles, dgr_mean, angles_smooth)
        # 误差带平滑处理
        _, y_dgr_upper = smooth_line(angles, dgr_mean + dgr_std, angles_smooth)
        _, y_dgr_lower = smooth_line(angles, dgr_mean - dgr_std, angles_smooth)

        ax.plot(x_dgr, y_dgr, linestyle='-', color=theme_color, linewidth=2.5, label='+ DGR')
        ax.fill_between(x_dgr, y_dgr_lower, y_dgr_upper, color=theme_color, alpha=0.25)

        # --- 绘制原始数据点 (可选，增加真实感) ---
        ax.scatter(angles, base_mean, color='gray', s=30, zorder=5, marker='o', edgecolors='white')
        ax.scatter(angles, dgr_mean, color=theme_color, s=30, zorder=5, marker='s', edgecolors='white')

        # --- 子图美化 ---
        ax.set_title(algo_name, fontsize=14, fontweight='bold', pad=10)
        ax.grid(True, linestyle=':', alpha=0.6)

        # 只在第一个子图显示图例，或者每个都显示（这里选择每个都显示，但在右下角，避免遮挡）
        ax.legend(loc='upper center', frameon=False, fontsize=10)

    # --- 全局标签设置 ---
    # 设定统一的 X 轴标签（在图的底部）
    fig.text(0.5, 0.04, 'Angle (degree)', ha='center', va='center', fontsize=16, fontweight='bold')
    # 设定统一的 Y 轴标签（在图的左侧）
    fig.text(0.04, 0.5, 'Backward Transfer (BWT)', ha='center', va='center', rotation='vertical', fontsize=16,
             fontweight='bold')

    # 调整布局，防止标签重叠
    plt.subplots_adjust(left=0.1, right=0.95, top=0.92, bottom=0.12, wspace=0.1, hspace=0.15)

    # 保存图片 (高分辨率 PDF 或 PNG)
    plt.savefig('bwt_facet_plot.png', dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    plot_facet_grid()