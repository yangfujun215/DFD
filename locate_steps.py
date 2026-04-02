from typing import Dict, Tuple, Optional, Union, List

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from methods.utils_diffusion import get_scheduler_config

# =============================================================================
# 1) Forward schedule（标准：从 get_scheduler_config(args) 构造）
# =============================================================================

def _build_betas_from_config(
    scheduler_config: Dict,
    T: Optional[int] = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """
    从 diffusers 风格 scheduler_config 构造训练用 betas（forward schedule）
    支持：
      - scaled_linear（SD1/SD2常用）
      - linear
    """
    beta_start = float(scheduler_config["beta_start"])
    beta_end = float(scheduler_config["beta_end"])
    beta_schedule = str(scheduler_config.get("beta_schedule", "scaled_linear"))
    T_cfg = int(scheduler_config["num_train_timesteps"])
    T = T_cfg if T is None else int(T)

    if beta_schedule == "scaled_linear":
        betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, T, dtype=dtype) ** 2
    elif beta_schedule == "linear":
        betas = torch.linspace(beta_start, beta_end, T, dtype=dtype)
    else:
        raise NotImplementedError(f"Unsupported beta_schedule: {beta_schedule}")

    betas = torch.clamp(betas, 1e-12, 0.999)
    return betas