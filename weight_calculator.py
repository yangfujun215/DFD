import torch
import numpy as np
import math
from scipy.ndimage import gaussian_filter1d
from typing import Dict, Tuple, Optional, Union, List
from methods.utils_diffusion import get_scheduler_config

# ============================================================
# 1) Build forward schedule from scheduler_config (standard)
# ============================================================

def _build_betas_from_config(
    scheduler_config: Dict,
    T: Optional[int] = None,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """
    Construct betas[t] from diffusers-like scheduler config.
    Supports:
      - beta_schedule: "scaled_linear" (SD1.x/SD2.x typical)
      - beta_schedule: "linear"
    """
    beta_start = float(scheduler_config["beta_start"])
    beta_end = float(scheduler_config["beta_end"])
    beta_schedule = str(scheduler_config.get("beta_schedule", "scaled_linear"))
    T_cfg = int(scheduler_config["num_train_timesteps"])
    T = T_cfg if T is None else int(T)

    if beta_schedule == "scaled_linear":
        # scaled_linear in diffusers: linspace(sqrt(beta_start), sqrt(beta_end))**2
        betas = torch.linspace(
            beta_start ** 0.5, beta_end ** 0.5, T, dtype=dtype, device=device
        ) ** 2
    elif beta_schedule == "linear":
        betas = torch.linspace(beta_start, beta_end, T, dtype=dtype, device=device)
    else:
        raise NotImplementedError(f"Unsupported beta_schedule: {beta_schedule}")

    # Safety clamp
    betas = torch.clamp(betas, 1e-12, 0.999)
    return betas

def build_forward_schedule_from_args(
    args: Dict,
    T: Optional[int] = None,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float64,
) -> Dict[str, torch.Tensor]:
    """
    Build forward diffusion schedule quantities:
      - betas[t]
      - alphas_cumprod[t] (a_bar)
      - logsnr[t]
      - sigma[t]
    aligned with utils_diffusion.get_scheduler_config(args).
    """
    cfg = get_scheduler_config(args)
    betas = _build_betas_from_config(cfg, T=T, device=device, dtype=dtype)
    alphas = 1.0 - betas
    a_bar = torch.cumprod(alphas, dim=0)

    eps = torch.tensor(1e-20, dtype=dtype, device=device)
    a_bar = torch.clamp(a_bar, eps, 1.0 - eps)

    logsnr = torch.log(a_bar / (1.0 - a_bar))
    sigma = torch.sqrt((1.0 - a_bar) / a_bar)

    return {
        "config": cfg,
        "betas": betas,
        "alphas_cumprod": a_bar,
        "logsnr": logsnr,
        "sigma": sigma,
    }

# ============================================================
# 2) PDAE weights (standard: based on SNR from a_bar)
# ============================================================

def compute_pdae_weights_standard(
    args: Dict,
    gamma: float = 0.5,
    T: Optional[int] = None,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """
    PDAE weight:
      snr[t] = a_bar/(1-a_bar)
      w[t] = snr^gamma / (1 + snr)
      normalize max(w)=1
    """
    sched = build_forward_schedule_from_args(args, T=T, device=device, dtype=dtype)
    a_bar = sched["alphas_cumprod"]
    snr = a_bar / (1.0 - a_bar)

    w = (snr ** float(gamma)) / (1.0 + snr)
    w = w / torch.max(w)
    return w

# ============================================================
# 3) TIF weights (standard: scale computed from a_bar)
# ============================================================

def compute_tif_weights_standard(
    args: Dict,
    d: float,
    delta_offset: float = 1.0,
    coarse_samples: int = 500,
    T: Optional[int] = None,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """
    TIF weight:
      scale[t] = sqrt(a_bar[t]) / (2*sqrt(2*(1-a_bar[t])))
      loss_fine[t]   = 1 - erf(scale[t]*d)
      loss_coarse[t] = sum_{j=0..coarse_samples-1} (1 - erf(scale[t]*(d+delta_offset+j)))
      w[t] = loss_fine / (loss_fine + loss_coarse)

    This version uses STANDARD SD schedule from get_scheduler_config(args).
    """
    sched = build_forward_schedule_from_args(args, T=T, device=device, dtype=dtype)
    a_bar = sched["alphas_cumprod"]

    # γ_t = √a_bar / (2 * √(2(1-a_bar)))
    scale = torch.sqrt(a_bar) / (2.0 * torch.sqrt(2.0 * (1.0 - a_bar)))

    # Use numpy math.erf for consistency with your original code
    scale_np = scale.detach().cpu().numpy().astype(np.float64)

    d = float(d)
    delta_offset = float(delta_offset)
    coarse_samples = int(coarse_samples)

    loss_fine = np.zeros(len(scale_np), dtype=np.float64)
    loss_coarse = np.zeros(len(scale_np), dtype=np.float64) + 1e-18

    for i in range(len(scale_np)):
        s = scale_np[i]
        loss_fine[i] = 1.0 - math.erf(s * d)
        for j in range(coarse_samples):
            loss_coarse[i] += 1.0 - math.erf(s * (d + delta_offset + j))

    w = loss_fine / (loss_fine + loss_coarse)
    return torch.from_numpy(w.astype(np.float64)).to(device=device, dtype=dtype)

# ============================================================
# 4) d from VAE latent (same as your current logic)
# ============================================================

@torch.no_grad()
def compute_vae_latent_distance(
    vae,
    image: torch.Tensor,      # [1, C, H, W]
    image_aug: torch.Tensor,  # [1, C, H, W]
    device: Union[str, torch.device] = "cuda",
) -> float:
    """
    d = || latent(image) - latent(image_aug) ||_2
    (latent = vae.encode(...).mean * 0.18215)
    """
    vae.eval()
    dtype = next(vae.parameters()).dtype

    image = image.to(device=device, dtype=dtype)
    image_aug = image_aug.to(device=device, dtype=dtype)

    latent = vae.encode(image).latent_dist.mean * 0.18215
    latent_aug = vae.encode(image_aug).latent_dist.mean * 0.18215

    diff_squared = (latent - latent_aug) ** 2
    pixel_dist_squared = diff_squared.sum(dim=1)           # [1, H, W]
    d = torch.sqrt(pixel_dist_squared.sum()).item()        # scalar
    return float(d)

@torch.no_grad()
def compute_vae_latent_distance_batch(
    vae,
    images: torch.Tensor,       # [B, C, H, W]
    images_aug: torch.Tensor,   # [B, C, H, W]
    device: Union[str, torch.device] = "cuda",
) -> List[float]:
    """
    Batch version of compute_vae_latent_distance.
    Encodes entire batch at once through VAE, then computes per-sample L2 distance.

    Returns:
        list of d values, length B
    """
    vae.eval()
    dtype = next(vae.parameters()).dtype

    images = images.to(device=device, dtype=dtype)
    images_aug = images_aug.to(device=device, dtype=dtype)

    latent = vae.encode(images).latent_dist.mean * 0.18215        # [B, 4, H, W]
    latent_aug = vae.encode(images_aug).latent_dist.mean * 0.18215

    diff_squared = (latent - latent_aug) ** 2                      # [B, 4, H, W]
    pixel_dist_squared = diff_squared.sum(dim=1)                   # [B, H, W]
    ds = torch.sqrt(pixel_dist_squared.view(images.shape[0], -1).sum(dim=1))  # [B]

    return ds.cpu().tolist()


# ============================================================
# 5) Public API: get_diffusion_weights (standard)
# ============================================================

def get_diffusion_weights_standard(
    args: Dict,
    weight_type: str,
    vae=None,
    images: Optional[torch.Tensor] = None,        # [B, C, H, W]
    images_aug: Optional[torch.Tensor] = None,    # [B, C, H, W]
    device: Union[str, torch.device] = "cuda",
    T: Optional[int] = None,
    delta_offset: float = 1.0,
    coarse_samples: int = 500,
    gamma_default: float = 0.5,
    out_dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, Optional[List[float]]]:
    """
    Standardized weight curves aligned with utils_diffusion.get_scheduler_config(args).

    Returns:
      weights:
        - uniform: [T]
        - pdae:    [T]
        - tif:     [B, T]
      ds:
        - None for uniform/pdae
        - list of d for tif (length B)

    Notes:
      - This function ONLY guarantees "forward noise schedule is standard/correct".
      - It does NOT do any reverse-step localization/mapping.
    """
    # Determine T from config if not provided
    cfg = get_scheduler_config(args)
    T_cfg = int(cfg["num_train_timesteps"])
    T = T_cfg if T is None else int(T)

    if weight_type == "uniform":
        return torch.ones(T, dtype=out_dtype, device="cpu"), None

    if weight_type.startswith("pdae"):
        # "pdae-0.5" or "pdae"
        parts = weight_type.split("-")
        gamma = float(parts[-1]) if len(parts) > 1 else float(gamma_default)
        w = compute_pdae_weights_standard(
            args=args, gamma=gamma, T=T, device="cpu", dtype=out_dtype
        )
        return w, None

    if weight_type == "tif":
        assert vae is not None and images is not None and images_aug is not None, \
            "TIF weights require vae, images, images_aug"
        assert images.shape == images_aug.shape, "images and images_aug must have same shape"

        B = images.shape[0]
        weights_list: List[torch.Tensor] = []
        ds: List[float] = []

        for b in range(B):
            d = compute_vae_latent_distance(
                vae=vae,
                image=images[b:b+1],
                image_aug=images_aug[b:b+1],
                device=device,
            )
            ds.append(d)

            w = compute_tif_weights_standard(
                args=args,
                d=d,
                delta_offset=delta_offset,
                coarse_samples=coarse_samples,
                T=T,
                device="cpu",          # 权重曲线放 CPU 就行
                dtype=out_dtype,
            )
            weights_list.append(w)

        weights = torch.stack(weights_list, dim=0)  # [B, T]
        return weights, ds

    raise ValueError(f"Unknown weight_type: {weight_type}")


# ============================================================================
# 噪声调度
# ============================================================================

# class SDNoiseSchedule:
#     """Stable Diffusion 噪声调度"""
#
#     def __init__(self, T: int = 1000):
#         self.T = T
#
#         # SD scaled_linear schedule
#         betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, T, dtype=torch.float64) ** 2
#         alphas = 1.0 - betas
#         self.alphas_cumprod = alphas.cumprod(dim=0)
#
#         self.log_snr = torch.log(self.alphas_cumprod / (1.0 - self.alphas_cumprod)).numpy()
#         self.sigma = torch.sqrt((1.0 - self.alphas_cumprod) / self.alphas_cumprod).numpy()
#
#     def t_to_logsnr(self, t):
#         return self.log_snr[t]
#
#     def logsnr_to_t(self, logsnr):
#         return int(np.abs(self.log_snr - logsnr).argmin())
#
#     def sigma_to_t(self, sigma):
#         return int(np.abs(self.sigma - sigma).argmin())
#
# # 全局 schedule 实例 (避免重复创建)
# _SCHEDULE = None
#
# def get_schedule(T=1000):
#     global _SCHEDULE
#     if _SCHEDULE is None or _SCHEDULE.T != T:
#         _SCHEDULE = SDNoiseSchedule(T)
#     return _SCHEDULE
#
# # ============================================================================
# # 采样器时间步
# # ============================================================================
#
# def get_sampler_timesteps(T: int, num_steps: int, sampler_type: str) -> Tuple[np.ndarray, np.ndarray]:
#     """
#     获取采样器时间步和对应的 logSNR
#
#     Returns:
#         timesteps: [num_steps] 时间步
#         logsnr: [num_steps] 对应的 logSNR
#     """
#     schedule = get_schedule(T)
#
#     if sampler_type in ['DDIM', 'PNDM', 'Euler', 'Euler a']:
#         # uniform_t
#         step_ratio = T // num_steps
#         timesteps = (np.arange(0, num_steps) * step_ratio)[::-1].copy()
#
#     elif sampler_type in ['DPM++ 2M', 'UniPC']:
#         # uniform_logsnr
#         target_logsnr = np.linspace(schedule.log_snr[-1], schedule.log_snr[0], num_steps)
#         timesteps = np.array([schedule.logsnr_to_t(ls) for ls in target_logsnr])
#
#     elif sampler_type in ['DPM++ 2M Karras', 'DPM++ SDE Karras']:
#         # karras
#         sigma_min, sigma_max = schedule.sigma[-1], schedule.sigma[0]
#         rho = 7.0
#         ramp = np.linspace(0, 1, num_steps)
#         sigmas = (sigma_max ** (1 / rho) + ramp * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
#         timesteps = np.array([schedule.sigma_to_t(s) for s in sigmas])
#     else:
#         # 默认 uniform_t
#         step_ratio = T // num_steps
#         timesteps = (np.arange(0, num_steps) * step_ratio)[::-1].copy()
#
#     logsnr = schedule.t_to_logsnr(timesteps.astype(int))
#     return timesteps.astype(np.int64), logsnr
#
# # ============================================================================
# # 单样本关键步定位
# # ============================================================================
#
# def locate_critical_steps_single(
#         tif_weights: torch.Tensor,
#         num_inference_steps: int,
#         sampler_type: str = 'DDIM',
#         smooth_sigma: float = 5.0,
#         threshold_percentile: float = 85.0
# ) -> Dict:
#     """
#     单样本关键步定位
#
#     Args:
#         tif_weights: [T] 单个样本的 TIF 权重
#         num_inference_steps: 推理步数
#         sampler_type: 采样器类型
#         smooth_sigma: 平滑参数
#         threshold_percentile: 阈值百分位
#
#     Returns:
#         Dict:
#             - critical_steps: 关键步索引 (逆向过程)
#             - critical_timesteps: 关键步对应的时间步 t
#             - critical_range: (start_step, end_step)
#             - forward_t_range: 前向过程关键区域 (t_start, t_end)
#     """
#     T = len(tif_weights)
#     weights = tif_weights.cpu().numpy() if torch.is_tensor(tif_weights) else tif_weights
#     schedule = get_schedule(T)
#
#     # 1. 平滑 + 求导，找特征变化剧烈的区域
#     weights_smooth = gaussian_filter1d(weights.astype(np.float64), sigma=smooth_sigma)
#     derivative = np.gradient(weights_smooth)
#
#     # 2. 找导数显著的区域
#     threshold = np.percentile(np.abs(derivative), threshold_percentile)
#     critical_mask = np.abs(derivative) > threshold
#     critical_indices = np.where(critical_mask)[0]
#
#     if len(critical_indices) == 0:
#         # fallback: 使用峰值附近
#         peak = np.argmax(weights)
#         critical_indices = np.arange(max(0, peak - 50), min(T, peak + 50))
#
#     # 3. 前向关键区域
#     t_start, t_end = int(critical_indices.min()), int(critical_indices.max())
#     logsnr_high = schedule.t_to_logsnr(t_start)  # 小 t -> 高 logSNR
#     logsnr_low = schedule.t_to_logsnr(t_end)  # 大 t -> 低 logSNR
#
#     # 4. 获取采样器时间步
#     sampler_timesteps, sampler_logsnr = get_sampler_timesteps(T, num_inference_steps, sampler_type)
#
#     # 5. 映射到逆向步
#     in_critical = (sampler_logsnr >= logsnr_low) & (sampler_logsnr <= logsnr_high)
#     critical_steps = np.where(in_critical)[0]
#
#     if len(critical_steps) == 0:
#         # 找最近的步
#         center = (logsnr_high + logsnr_low) / 2
#         critical_steps = np.array([np.abs(sampler_logsnr - center).argmin()])
#
#     return {
#         'critical_steps': critical_steps,
#         'critical_timesteps': sampler_timesteps[critical_steps],
#         'critical_range': (int(critical_steps.min()), int(critical_steps.max())),
#         'forward_t_range': (t_start, t_end),
#         'num_critical_steps': len(critical_steps)
#     }

# def compute_tif_weights(T, d, delta_offset=1.0, scale=None):
#     """计算 TIF 权重"""
#     # betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, T) ** 2
#     # betas = torch.linspace(0.0001, 0.02, T) # 这里的加噪权重是对1000个时间步而言，如果要改时间步要改这里对应的参数调度
#     # alphas = 1 - betas
#     # alphas_cumprod = alphas.cumprod(dim=0)
#     betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, T) ** 2
#     alphas_cumprod = (1 - betas).cumprod(dim=0)
#
#     # γ_t = √ᾱ_t / (2 * √(2(1-ᾱ_t)))
#     scale = alphas_cumprod.sqrt() / (2 * (2 * (1 - alphas_cumprod)).sqrt())
#
#     loss_fine = np.zeros(T, dtype=np.float64)
#     loss_coarse = np.zeros(T, dtype=np.float64) + 1e-18
#
#     for i in range(T):
#         loss_fine[i] = 1 - math.erf(scale[i].item() * d)
#         for j in range(500):
#             loss_coarse[i] += 1 - math.erf(scale[i].item() * (d + delta_offset + j))
#
#     w = loss_fine / (loss_fine + loss_coarse)
#     return torch.from_numpy(w.astype(np.float64))

# def compute_single_sample_weight_with_critical_steps(vae, image, image_aug, device, T=1000, delta_offset=1.0,
#     num_inference_steps=50,
#     sampler_type='DDIM'):
#     """从数据计算 fine-grain edit distance
#
#     vae: VAE 编码器
#     dataloader: 数据加载器
#     augmentation: 数据增强函数，输入图像返回增强后的图像
#     delta_star: 增强造成的平均像素距离
#
#     """
#     embeddings_list = []

#     # VAE编码
#     vae.eval()
#     with torch.no_grad():
#         dtype = next(vae.parameters()).dtype
#
#         image = image.to(device=device, dtype=dtype)
#         image_aug = image_aug.to(device=device, dtype=dtype)
#
#         # VAE 编码（使用 mean 和标准缩放因子）
#         latent = vae.encode(image).latent_dist.mean * 0.18215
#         latent_aug = vae.encode(image_aug).latent_dist.mean * 0.18215
#
#         # 计算 delta (L2 范数)
#         diff_squared = (latent - latent_aug) ** 2
#         pixel_dist_squared = diff_squared.sum(dim=1)  # [1, H, W]
#         d = torch.sqrt(pixel_dist_squared.sum()).item()  # 标量
#
#         # 计算 TIF 权重
#         weights = compute_tif_weights(T, d, delta_offset)
#
#         # 定位关键步
#         critical_info = locate_critical_steps_single(
#             weights,
#             num_inference_steps,
#             sampler_type
#         )
#         critical_info['d'] = d  # 保存 d 值
#
#         return weights.to(device), critical_info
#
# def get_diffusion_weights(weight_type, vae=None, images=None, images_aug=None,
#                           device='cuda', T=1000, delta_offset=1.0, num_inference_steps=50, sampler_type='DDIM'):
#     """
#     获取扩散模型权重
#
#     Args:
#         weight_type: 'uniform', 'pdae-{gamma}' (如 'pdae-0.5'), 'tif'
#         vae: VAE 模型 (TIF 权重需要)
#         dataloader: 数据加载器 (TIF 权重需要)
#         device: 计算设备
#         T, beta_start, beta_end: 调度器参数
#
#     Returns:
#         weights: torch.Tensor, shape [T]
#     """
#     if weight_type == 'uniform':
#         return torch.ones(T)
#
#     elif weight_type.startswith('pdae'):
#         gamma = float(weight_type.split('-')[-1])
#         return compute_pdae_weights(T, beta_start, beta_end, gamma)
#
#     elif weight_type == 'tif':
#         assert vae is not None and images is not None and images_aug is not None, \
#             "TIF weights require vae, images and images_aug"
#         # d = find_finegrain_edit(vae, dataloader, device)
#
#         B = images.shape[0]
#         weights_list = []
#         critical_steps_list = []
#         # 单样本逐个计算
#
#
#         for b in range(B):
#             w, critical_info = compute_single_sample_weight_with_critical_steps(
#                 vae=vae,
#                 image=images[b:b + 1],
#                 image_aug=images_aug[b:b + 1],
#                 device=device,
#                 T=T,
#                 delta_offset=delta_offset,
#                 num_inference_steps=num_inference_steps,
#                 sampler_type=sampler_type
#             )
#             weights_list.append(w.cpu())
#             critical_steps_list.append(critical_info)
#
#         return torch.stack(weights_list, dim=0)  # [B, T]
#
#     else:
#         raise ValueError(f"Unknown weight_type: {weight_type}")
