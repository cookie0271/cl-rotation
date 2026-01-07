import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline
import warnings

# 忽略 SciPy 在 Log 轴插值时的警告
warnings.filterwarnings("ignore", category=UserWarning)

# ==========================================
# 1. 配置区域：在这里输入你的真实数据
# ==========================================

# *** 关键修改 1：X 轴从 Angle 替换为 Gamma (对数刻度) ***
# 假设 Gamma (γ) 的取值为 [0.1, 1, 10, 100, 1000]，共 5 个点
gamma_values = np.array([0.1, 1.0, 10.0, 100.0, 1000.0])

# *** 关键修改 2：数据替换为 ACC-Task1 随 Gamma 的变化 ***
# 数据长度必须与 gamma_values 的长度一致 (5个点)
# (数据根据 image_025761.png 趋势模拟，请替换为你的真实 ACC-Task1 均值和标准差)
DATA_INPUT = {
    "SI": {
        "base_mean": np.array([0.6492,0.6614,0.6152,0.2526,0.2]),  # Baseline 快速下降
        "base_std": np.array([0.00313, 0.00327, 0.00341, 0.00256, 0.00291]),
        "dgr_mean": np.array([0.689,0.6796,0.6818,0.6352,0.6111]),  # DGR 保持鲁棒
        "dgr_std": np.array([0.00258, 0.00269, 0.00271, 0.00276, 0.00271]),
        "color": "#1f77b4"
    },
    "EWC": {
        "base_mean": np.array([0.6298,0.615,0.607,0.4668,0.2165]),
        "base_std": np.array([0.00421, 0.00438, 0.00455, 0.00473, 0.00492]),
        "dgr_mean": np.array([0.6828,0.6742,0.6754,0.6834,0.6166]),
        "dgr_std": np.array([0.00409, 0.00418, 0.00421, 0.00427, 0.00429]),
        "color": "#2ca02c"
    },
    "MAS": {
        "base_mean": np.array([0.6606,0.6148,0.3060,0.1928,0.2]),
        "base_std": np.array([0.00679, 0.00695, 0.00712, 0.00730, 0.00621]),
        "dgr_mean": np.array([0.6948,0.7038,0.6848,0.6280,0.6243]),
        "dgr_std": np.array([0.00378, 0.00386, 0.00391, 0.00397, 0.00403]),
        "color": "#ff7f0e"
    },
    "Rwalk": {
        "base_mean": np.array([0.6164,0.6018,0.4996,0.2790,0.2066]),
        "base_std": np.array([0.00281, 0.00289, 0.00294, 0.00301, 0.00305]),
        "dgr_mean": np.array([0.6464,0.6394,0.6344,0.63254,0.6101]),
        "dgr_std": np.array([0.00179, 0.00187, 0.00191, 0.00196, 0.00202]),
        "color": "#9467bd"
    }
}

# 标准差放大因子：对于 ACC 数据，通常不需要放大，或者使用较小的因子
std_magnification_factor = 1

for algo_name, data in DATA_INPUT.items():
    data['base_std'] = data['base_std'] * std_magnification_factor
    data['dgr_std'] = data['dgr_std'] * std_magnification_factor

# ==========================================
# 2. 绘图设置：顶刊风格参数
# ==========================================

# *** 关键修改 3：禁用平滑处理 ***
# Gamma 轴数据点少且是 Log 刻度，不建议使用平滑，直接用折线连接
ENABLE_SMOOTHING = False

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 12,
    'axes.linewidth': 1.5,
    'xtick.major.width': 1.5,
    'ytick.major.width': 1.5,
    'axes.spines.top': False,
    'axes.spines.right': False
})


def smooth_line(x, y, x_new):
    """如果 ENABLE_SMOOTHING=False，则直接返回原始数据"""
    if not ENABLE_SMOOTHING:
        return x, y

    # 原始平滑逻辑（当点数多时启用）
    k_val = 3 if len(x) > 3 else 2
    spl = make_interp_spline(x, y, k=k_val)
    y_smooth = spl(x_new)
    return x_new, y_smooth


# ==========================================
# 3. 绘图逻辑
# ==========================================

def plot_facet_grid():
    # 创建 2x2 的画布，共享 X 和 Y 轴
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    axes = axes.flatten()

    # 用于平滑插值的 X 轴点 (由于禁用平滑，此变量实际上未被使用)
    gamma_smooth = np.linspace(gamma_values.min(), gamma_values.max(), 300)

    # 设定统一的 Y 轴范围 (0.0 到 0.75 左右，匹配 ACC 范围)
    Y_MIN = 0.1
    Y_MAX = 0.75

    for i, (algo_name, data) in enumerate(DATA_INPUT.items()):
        ax = axes[i]
        theme_color = data['color']

        # --- 绘制 Baseline (虚线 + 浅色带) ---
        x_base, y_base = smooth_line(gamma_values, data['base_mean'], gamma_smooth)
        _, y_base_upper = smooth_line(gamma_values, data['base_mean'] + data['base_std'], gamma_smooth)
        _, y_base_lower = smooth_line(gamma_values, data['base_mean'] - data['base_std'], gamma_smooth)

        ax.plot(x_base, y_base, linestyle='--', color='gray', linewidth=2, label='Baseline')
        ax.fill_between(x_base, y_base_lower, y_base_upper, color='gray', alpha=0.2, zorder=1)

        # --- 绘制 DGR (实线 + 主题色带) ---
        x_dgr, y_dgr = smooth_line(gamma_values, data['dgr_mean'], gamma_smooth)
        _, y_dgr_upper = smooth_line(gamma_values, data['dgr_mean'] + data['dgr_std'], gamma_smooth)
        _, y_dgr_lower = smooth_line(gamma_values, data['dgr_mean'] - data['dgr_std'], gamma_smooth)

        ax.plot(x_dgr, y_dgr, linestyle='-', color=theme_color, linewidth=2.5, label='+ DGR', zorder=2)
        ax.fill_between(x_dgr, y_dgr_lower, y_dgr_upper, color=theme_color, alpha=0.25, zorder=1)

        # --- 绘制原始数据点 (强调测量值) ---
        ax.scatter(gamma_values, data['base_mean'], color='gray', s=30, zorder=5, marker='o', edgecolors='white')
        ax.scatter(gamma_values, data['dgr_mean'], color=theme_color, s=30, zorder=5, marker='s', edgecolors='white')

        # --- 子图美化与 Log X 轴设置 ---
        ax.set_xscale('log')  # *** 关键设置：Log X 轴 ***
        ax.set_xticks(gamma_values)
        ax.set_xticklabels([f'{g}' if g >= 1 else f'{g}' for g in gamma_values])  # 避免科学计数法

        ax.set_ylim(Y_MIN, Y_MAX)
        ax.set_title(algo_name, fontsize=14, fontweight='bold', pad=10)
        ax.grid(True, linestyle=':', alpha=0.6)

        # 仅在左上角子图显示一次图例
        if i == 0:
            ax.legend(loc='upper right', frameon=False, fontsize=10)

    # --- 全局标签设置 ---
    # *** 关键修改 4：X 轴标签替换 ***
    fig.text(0.5, 0.04, r'$\gamma$ (Gamma) [Log Scale]', ha='center', va='center', fontsize=16, fontweight='bold')
    # *** 关键修改 5：Y 轴标签替换 ***
    fig.text(0.04, 0.5, 'ACC-Task1', ha='center', va='center', rotation='vertical', fontsize=16,
             fontweight='bold')

    # 调整布局
    plt.subplots_adjust(left=0.1, right=0.95, top=0.92, bottom=0.12, wspace=0.1, hspace=0.15)

    # 保存图片
    plt.savefig('acc_gamma_facet_plot.png', dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    plot_facet_grid()