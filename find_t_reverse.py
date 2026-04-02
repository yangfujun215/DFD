import torch
import numpy as np
import math
from scipy.ndimage import gaussian_filter1d
from typing import Dict, Tuple, Optional


# ============================================================================
# 噪声调度
# ============================================================================

class SDNoiseSchedule:
    """Stable Diffusion 噪声调度"""

    def __init__(self, T: int = 1000):
        self.T = T

        # SD scaled_linear schedule
        betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, T, dtype=torch.float64) ** 2
        alphas = 1.0 - betas
        self.alphas_cumprod = alphas.cumprod(dim=0)

        self.log_snr = torch.log(self.alphas_cumprod / (1.0 - self.alphas_cumprod)).numpy()
        self.sigma = torch.sqrt((1.0 - self.alphas_cumprod) / self.alphas_cumprod).numpy()

    def t_to_logsnr(self, t):
        return self.log_snr[t]

    def logsnr_to_t(self, logsnr):
        return int(np.abs(self.log_snr - logsnr).argmin())

    def sigma_to_t(self, sigma):
        return int(np.abs(self.sigma - sigma).argmin())


# 全局 schedule 实例 (避免重复创建)
_SCHEDULE = None


def get_schedule(T=1000):
    global _SCHEDULE
    if _SCHEDULE is None or _SCHEDULE.T != T:
        _SCHEDULE = SDNoiseSchedule(T)
    return _SCHEDULE

# ============================================================================
# 采样器时间步
# ============================================================================

def get_sampler_timesteps(T: int, num_steps: int, sampler_type: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    获取采样器时间步和对应的 logSNR

    Returns:
        timesteps: [num_steps] 时间步
        logsnr: [num_steps] 对应的 logSNR
    """
    schedule = get_schedule(T)

    if sampler_type in ['DDIM', 'PNDM', 'Euler', 'Euler a']:
        # uniform_t
        step_ratio = T // num_steps
        timesteps = (np.arange(0, num_steps) * step_ratio)[::-1].copy()

    elif sampler_type in ['DPM++ 2M', 'UniPC']:
        # uniform_logsnr
        target_logsnr = np.linspace(schedule.log_snr[-1], schedule.log_snr[0], num_steps)
        timesteps = np.array([schedule.logsnr_to_t(ls) for ls in target_logsnr])

    elif sampler_type in ['DPM++ 2M Karras', 'DPM++ SDE Karras']:
        # karras
        sigma_min, sigma_max = schedule.sigma[-1], schedule.sigma[0]
        rho = 7.0
        ramp = np.linspace(0, 1, num_steps)
        sigmas = (sigma_max ** (1 / rho) + ramp * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
        timesteps = np.array([schedule.sigma_to_t(s) for s in sigmas])
    else:
        # 默认 uniform_t
        step_ratio = T // num_steps
        timesteps = (np.arange(0, num_steps) * step_ratio)[::-1].copy()

    logsnr = schedule.t_to_logsnr(timesteps.astype(int))
    return timesteps.astype(np.int64), logsnr

# ============================================================================
# 单样本关键步定位
# ============================================================================

def locate_critical_steps_single(
        tif_weights: torch.Tensor,
        num_inference_steps: int,
        sampler_type: str = 'DDIM',
        smooth_sigma: float = 5.0,
        threshold_percentile: float = 85.0
) -> Dict:
    """
    单样本关键步定位

    Args:
        tif_weights: [T] 单个样本的 TIF 权重
        num_inference_steps: 推理步数
        sampler_type: 采样器类型
        smooth_sigma: 平滑参数
        threshold_percentile: 阈值百分位

    Returns:
        Dict:
            - critical_steps: 关键步索引 (逆向过程)
            - critical_timesteps: 关键步对应的时间步 t
            - critical_range: (start_step, end_step)
            - forward_t_range: 前向过程关键区域 (t_start, t_end)
    """
    T = len(tif_weights)
    weights = tif_weights.cpu().numpy() if torch.is_tensor(tif_weights) else tif_weights
    schedule = get_schedule(T)

    # 1. 平滑 + 求导，找特征变化剧烈的区域
    weights_smooth = gaussian_filter1d(weights.astype(np.float64), sigma=smooth_sigma)
    derivative = np.gradient(weights_smooth)

    # 2. 找导数显著的区域
    threshold = np.percentile(np.abs(derivative), threshold_percentile)
    critical_mask = np.abs(derivative) > threshold
    critical_indices = np.where(critical_mask)[0]

    if len(critical_indices) == 0:
        # fallback: 使用峰值附近
        peak = np.argmax(weights)
        critical_indices = np.arange(max(0, peak - 50), min(T, peak + 50))

    # 3. 前向关键区域
    t_start, t_end = int(critical_indices.min()), int(critical_indices.max())
    logsnr_high = schedule.t_to_logsnr(t_start)  # 小 t -> 高 logSNR
    logsnr_low = schedule.t_to_logsnr(t_end)  # 大 t -> 低 logSNR

    # 4. 获取采样器时间步
    sampler_timesteps, sampler_logsnr = get_sampler_timesteps(T, num_inference_steps, sampler_type)

    # 5. 映射到逆向步
    in_critical = (sampler_logsnr >= logsnr_low) & (sampler_logsnr <= logsnr_high)
    critical_steps = np.where(in_critical)[0]

    if len(critical_steps) == 0:
        # 找最近的步
        center = (logsnr_high + logsnr_low) / 2
        critical_steps = np.array([np.abs(sampler_logsnr - center).argmin()])

    return {
        'critical_steps': critical_steps,
        'critical_timesteps': sampler_timesteps[critical_steps],
        'critical_range': (int(critical_steps.min()), int(critical_steps.max())),
        'forward_t_range': (t_start, t_end),
        'num_critical_steps': len(critical_steps)
    }


# ============================================================================
# Legacy: LogSNRFeatureLocalizer class (kept for reference / visualization)
# ============================================================================

class LogSNRFeatureLocalizer:
    """logSNR-based feature localizer with visualization support."""

    def __init__(self, T=1000):
        self.T = T
        schedule = get_schedule(T)
        self.log_snr = torch.from_numpy(schedule.log_snr)

    def logsnr_to_t(self, logsnr):
        return int(torch.abs(self.log_snr - logsnr).argmin().item())

    def convert_tif_to_logsnr_space(self, tif_weights):
        """
        将 TIF 权重从 t 空间转换到 logSNR 空间

        Args:
            tif_weights: [T] 在 t 空间的 TIF 权重

        Returns:
            log_snr_values: logSNR 值
            tif_in_logsnr: 对应的 TIF 权重
        """
        return self.log_snr.numpy(), tif_weights.numpy()

    def find_critical_region_by_derivative(self, tif_weights, smooth_sigma=5,
                                           threshold_percentile=90):
        """
        通过导数找到特征丢失的关键区域

        这是你提到的方法：找 |dL/dt| 最大的区间

        Args:
            tif_weights: [T] TIF 权重
            smooth_sigma: 高斯平滑的 sigma
            threshold_percentile: 导数阈值的百分位数

        Returns:
            dict: 关键区域信息，包含 t 空间和 logSNR 空间的表示
        """
        weights = tif_weights.numpy() if torch.is_tensor(tif_weights) else tif_weights

        # 平滑处理（避免噪声干扰）
        weights_smooth = gaussian_filter1d(weights, sigma=smooth_sigma)

        # 计算一阶导数
        dL_dt = np.gradient(weights_smooth)

        # 找到导数绝对值超过阈值的区域
        threshold = np.percentile(np.abs(dL_dt), threshold_percentile)
        critical_mask = np.abs(dL_dt) > threshold

        # 找连续的关键区域
        critical_indices = np.where(critical_mask)[0]

        if len(critical_indices) == 0:
            return None

        # 找到主要的关键区间
        # 使用连续性分析找到主要的变化区域
        gaps = np.diff(critical_indices)
        split_points = np.where(gaps > 10)[0] + 1  # 间隔超过10认为是不同区域

        regions = np.split(critical_indices, split_points)

        # 找最显著的区域（导数变化最大）
        main_region = max(regions, key=lambda r: np.abs(dL_dt[r]).sum() if len(r) > 0 else 0)

        if len(main_region) == 0:
            return None

        t_start, t_end = main_region[0], main_region[-1]

        # 转换到 logSNR 空间
        logsnr_start = self.log_snr[t_start].item()
        logsnr_end = self.log_snr[t_end].item()

        # 找导数最大的点（特征丢失最剧烈的位置）
        peak_derivative_idx = critical_indices[np.abs(dL_dt[critical_indices]).argmax()]

        return {
            't_space': {
                'critical_start': t_start,
                'critical_end': t_end,
                'peak_change': peak_derivative_idx,
                'derivative': dL_dt
            },
            'logsnr_space': {
                'critical_start': logsnr_start,
                'critical_end': logsnr_end,
                'peak_change': self.log_snr[peak_derivative_idx].item()
            },
            'weights_smooth': weights_smooth
        }

    def map_to_sampler_steps(self, critical_region, num_inference_steps=50,
                             sampler_type='logsnr_uniform'):
        """
        将关键区域映射到采样器的具体步数

        Args:
            critical_region: find_critical_region_by_derivative 的输出
            num_inference_steps: 采样器总步数
            sampler_type: 'uniform_t', 'logsnr_uniform', 或 'custom'

        Returns:
            dict: 采样器步数区间
        """
        if sampler_type == 'uniform_t':
            # 在 t 空间均匀采样
            sampler_steps = torch.linspace(self.T - 1, 0, num_inference_steps)
            sampler_logsnr = self.log_snr[sampler_steps.long()]

        elif sampler_type == 'logsnr_uniform':
            # 在 logSNR 空间均匀采样（更好的采样器接近这个）
            logsnr_min, logsnr_max = self.log_snr[-1], self.log_snr[0]
            sampler_logsnr = torch.linspace(logsnr_min, logsnr_max, num_inference_steps)
            sampler_steps = torch.tensor([self.logsnr_to_t(ls) for ls in sampler_logsnr])

        else:
            raise ValueError(f"Unknown sampler_type: {sampler_type}")

        # 找到关键 logSNR 区间对应的采样器步数
        logsnr_start = critical_region['logsnr_space']['critical_start']
        logsnr_end = critical_region['logsnr_space']['critical_end']

        # 注意：logSNR 是递减的（t 越大，logSNR 越小）
        # 所以 critical_start (小 t) 对应较大的 logSNR
        # critical_end (大 t) 对应较小的 logSNR

        sampler_logsnr_np = sampler_logsnr.numpy()

        # 逆向过程：从大 t（小 logSNR）到小 t（大 logSNR）
        # 找到采样器在哪些步进入和离开关键区域

        # 采样器步的 logSNR 在关键区间内的步
        in_critical = (sampler_logsnr_np >= logsnr_end) & (sampler_logsnr_np <= logsnr_start)
        critical_step_indices = np.where(in_critical)[0]

        if len(critical_step_indices) == 0:
            # 关键区域太窄，找最近的步
            distances = np.minimum(
                np.abs(sampler_logsnr_np - logsnr_start),
                np.abs(sampler_logsnr_np - logsnr_end)
            )
            closest_step = distances.argmin()
            critical_step_indices = np.array([closest_step])

        return {
            'sampler_type': sampler_type,
            'total_steps': num_inference_steps,
            'critical_steps': critical_step_indices,
            'critical_step_range': (critical_step_indices[0], critical_step_indices[-1]),
            'sampler_logsnr': sampler_logsnr_np,
            'sampler_t': sampler_steps.numpy()
        }


def analyze_and_visualize(tif_weights, num_inference_steps=50):
    """完整的分析和可视化流程"""

    localizer = LogSNRFeatureLocalizer(T=len(tif_weights))

    # 1. 找到关键区域
    critical = localizer.find_critical_region_by_derivative(tif_weights)

    if critical is None:
        print("未找到显著的特征变化区域")
        return

    # 2. 映射到不同采样器
    mapping_uniform_t = localizer.map_to_sampler_steps(
        critical, num_inference_steps, 'uniform_t')
    mapping_logsnr = localizer.map_to_sampler_steps(
        critical, num_inference_steps, 'logsnr_uniform')

    # 3. 打印分析结果
    print("=" * 60)
    print("特征丢失关键区域分析")
    print("=" * 60)

    print(f"\n【前向过程 - t 空间】")
    print(f"  关键区间: t = {critical['t_space']['critical_start']} → {critical['t_space']['critical_end']}")
    print(f"  变化最剧烈点: t = {critical['t_space']['peak_change']}")

    print(f"\n【前向过程 - logSNR 空间】")
    print(
        f"  关键区间: logSNR = {critical['logsnr_space']['critical_start']:.2f} → {critical['logsnr_space']['critical_end']:.2f}")
    print(f"  变化最剧烈点: logSNR = {critical['logsnr_space']['peak_change']:.2f}")

    print(f"\n【逆向过程 - 均匀 t 采样器 ({num_inference_steps} 步)】")
    print(
        f"  关键步数: step {mapping_uniform_t['critical_step_range'][0]} → {mapping_uniform_t['critical_step_range'][1]}")
    print(f"  具体步: {mapping_uniform_t['critical_steps']}")

    print(f"\n【逆向过程 - 均匀 logSNR 采样器 ({num_inference_steps} 步)】")
    print(f"  关键步数: step {mapping_logsnr['critical_step_range'][0]} → {mapping_logsnr['critical_step_range'][1]}")
    print(f"  具体步: {mapping_logsnr['critical_steps']}")

    # 4. 可视化
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    weights = tif_weights.numpy() if torch.is_tensor(tif_weights) else tif_weights
    t_vals = np.arange(len(weights))
    logsnr_vals = localizer.log_snr.numpy()

    # 图1: 原始 TIF 权重 (t 空间)
    ax1 = axes[0, 0]
    ax1.plot(t_vals, weights, 'b-', alpha=0.5, label='Original')
    ax1.plot(t_vals, critical['weights_smooth'], 'b-', linewidth=2, label='Smoothed')
    ax1.axvspan(critical['t_space']['critical_start'],
                critical['t_space']['critical_end'],
                alpha=0.3, color='red', label='Critical region')
    ax1.axvline(critical['t_space']['peak_change'], color='red', linestyle='--', label='Peak change')
    ax1.set_xlabel('Timestep t')
    ax1.set_ylabel('TIF Weight')
    ax1.set_title('TIF Weights in t-space')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 图2: TIF 权重 (logSNR 空间)
    ax2 = axes[0, 1]
    ax2.plot(logsnr_vals, weights, 'g-', alpha=0.5)
    ax2.plot(logsnr_vals, critical['weights_smooth'], 'g-', linewidth=2)
    ax2.axvspan(critical['logsnr_space']['critical_end'],  # 注意顺序，logSNR 递减
                critical['logsnr_space']['critical_start'],
                alpha=0.3, color='red')
    ax2.axvline(critical['logsnr_space']['peak_change'], color='red', linestyle='--')
    ax2.set_xlabel('log SNR')
    ax2.set_ylabel('TIF Weight')
    ax2.set_title('TIF Weights in logSNR-space')
    ax2.grid(True, alpha=0.3)

    # 图3: 导数 (用于定位)
    ax3 = axes[0, 2]
    derivative = critical['t_space']['derivative']
    ax3.plot(t_vals, derivative, 'purple', linewidth=1.5)
    ax3.axhline(0, color='gray', linestyle='-', alpha=0.5)
    ax3.axvspan(critical['t_space']['critical_start'],
                critical['t_space']['critical_end'],
                alpha=0.3, color='red')
    ax3.set_xlabel('Timestep t')
    ax3.set_ylabel('dL/dt')
    ax3.set_title('Derivative (for localization)')
    ax3.grid(True, alpha=0.3)

    # 图4: 采样器步在 logSNR 空间的分布
    ax4 = axes[1, 0]
    ax4.scatter(np.arange(num_inference_steps), mapping_uniform_t['sampler_logsnr'],
                c='blue', s=20, label='Uniform t', alpha=0.7)
    ax4.scatter(np.arange(num_inference_steps), mapping_logsnr['sampler_logsnr'],
                c='red', s=20, label='Uniform logSNR', alpha=0.7)
    ax4.axhspan(critical['logsnr_space']['critical_end'],
                critical['logsnr_space']['critical_start'],
                alpha=0.2, color='yellow', label='Critical logSNR')
    ax4.set_xlabel('Sampler step index')
    ax4.set_ylabel('log SNR')
    ax4.set_title('Sampler Steps in logSNR Space')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 图5: 均匀 t 采样器的关键步高亮
    ax5 = axes[1, 1]
    colors = ['red' if i in mapping_uniform_t['critical_steps'] else 'blue'
              for i in range(num_inference_steps)]
    ax5.bar(np.arange(num_inference_steps),
            np.ones(num_inference_steps), color=colors, alpha=0.7)
    ax5.set_xlabel('Sampler step index')
    ax5.set_title(f'Uniform-t Sampler: Critical Steps {mapping_uniform_t["critical_step_range"]}')
    ax5.set_yticks([])

    # 图6: 均匀 logSNR 采样器的关键步高亮
    ax6 = axes[1, 2]
    colors = ['red' if i in mapping_logsnr['critical_steps'] else 'green'
              for i in range(num_inference_steps)]
    ax6.bar(np.arange(num_inference_steps),
            np.ones(num_inference_steps), color=colors, alpha=0.7)
    ax6.set_xlabel('Sampler step index')
    ax6.set_title(f'Uniform-logSNR Sampler: Critical Steps {mapping_logsnr["critical_step_range"]}')
    ax6.set_yticks([])

    plt.tight_layout()
    plt.savefig('feature_localization_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()

    return {
        'localizer': localizer,
        'critical_region': critical,
        'mapping_uniform_t': mapping_uniform_t,
        'mapping_logsnr': mapping_logsnr
    }