"""
U-Net Feature Extraction (Reverse-process)
===========================================
Extracts conv feature maps from U-Net ResnetBlock2D outputs during
forward diffusion at critical timesteps [k_s, k_e].

Single-path extraction: only the input image is processed (no augmented path).
Features are averaged across timesteps for each layer.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional


# ---------------------------------------------------------------------------
# UNet Feature Extractor (conv features only)
# ---------------------------------------------------------------------------
class UNetFeatureExtractor:
    """
    Registers hooks on UNet2DConditionModel to extract conv features
    from ResnetBlock2D outputs during a forward pass.
    """

    def __init__(self, unet: nn.Module):
        self.unet = unet
        self.conv_features: Dict[str, torch.Tensor] = {}
        self._hooks: List[torch.utils.hooks.RemovableHook] = []
        self._setup_conv_hooks()

    def _setup_conv_hooks(self):
        named_blocks = []
        # down blocks
        for i, block in enumerate(self.unet.down_blocks):
            if hasattr(block, "resnets"):
                for j, resnet in enumerate(block.resnets):
                    name = f"down_{i}_resnet_{j}"
                    named_blocks.append((name, resnet))
        # mid block
        if hasattr(self.unet.mid_block, "resnets"):
            for j, resnet in enumerate(self.unet.mid_block.resnets):
                name = f"mid_resnet_{j}"
                named_blocks.append((name, resnet))
        # up blocks
        for i, block in enumerate(self.unet.up_blocks):
            if hasattr(block, "resnets"):
                for j, resnet in enumerate(block.resnets):
                    name = f"up_{i}_resnet_{j}"
                    named_blocks.append((name, resnet))

        for name, module in named_blocks:
            hook = module.register_forward_hook(self._make_conv_hook(name))
            self._hooks.append(hook)

    def _make_conv_hook(self, name):
        store = self.conv_features

        def hook_fn(module, input, output):
            store[name] = output.detach()

        return hook_fn

    def clear(self):
        """Clear stored features."""
        self.conv_features.clear()

    def remove_hooks(self):
        """Remove all hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def extract(self, latent: torch.Tensor, timestep: torch.Tensor,
                encoder_hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Run a single UNet forward pass and return captured conv features.

        Returns:
            conv_features: {layer_name: Tensor [B, C, H, W]}
        """
        self.clear()
        with torch.no_grad():
            self.unet(latent, timestep, encoder_hidden_states=encoder_hidden_states)
        return dict(self.conv_features)


# ---------------------------------------------------------------------------
# Helper: average features across timesteps
# ---------------------------------------------------------------------------
def _average_feature_dicts(feature_list: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Average features across multiple timesteps."""
    if len(feature_list) == 1:
        return feature_list[0]
    result = {}
    keys = feature_list[0].keys()
    for key in keys:
        tensors = [d[key] for d in feature_list if key in d]
        if tensors:
            result[key] = torch.stack(tensors, dim=0).mean(dim=0)
    return result


def _concat_feature_dicts(dict_list: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Concatenate features from sub-batches along batch dim (dim=0)."""
    result = {}
    keys = dict_list[0].keys()
    for key in keys:
        tensors = [d[key] for d in dict_list if key in d]
        if tensors:
            result[key] = torch.cat(tensors, dim=0)
    return result


# ---------------------------------------------------------------------------
# Single-path feature extraction at critical timesteps
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_diffusion_features(
    unet: nn.Module,
    vae: nn.Module,
    scheduler_config: dict,
    text_encoder: nn.Module,
    tokenizer,
    image: torch.Tensor,              # [1, C, H, W] in [-1, 1]
    device: torch.device,
    extractor: UNetFeatureExtractor,
    critical_timesteps: List[int],
) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, torch.Tensor]]]:
    """
    Single-path forward diffusion + feature extraction at critical timesteps.

    For each timestep k in [k_s, k_e]:
      1. z_t = √ᾱ_t * z₀ + √(1-ᾱ_t) * ε
      2. Run UNet forward, capture conv features

    Returns:
        averaged_features: {layer_name: [B, C, H, W]} averaged across timesteps
        per_step_features: list of feature dicts, one per timestep (for CKA)
    """
    dtype = next(vae.parameters()).dtype

    # 1. VAE encode
    z0 = vae.encode(image.to(device, dtype=dtype)).latent_dist.mean * 0.18215

    # 2. Build alphas_cumprod from scheduler_config
    beta_start = float(scheduler_config["beta_start"])
    beta_end = float(scheduler_config["beta_end"])
    T = int(scheduler_config["num_train_timesteps"])
    betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, T, dtype=torch.float64) ** 2
    alphas_cumprod = (1.0 - betas).cumprod(dim=0)

    # 3. Sample noise
    eps = torch.randn_like(z0)

    # 4. Unconditional text embedding (empty prompt)
    text_input = tokenizer(
        [""], padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True, return_tensors="pt",
    )
    encoder_hidden = text_encoder(text_input.input_ids.to(device))[0]
    encoder_hidden = encoder_hidden.to(dtype=dtype)

    # 5. Extract features at each critical timestep
    per_step_features = []
    for t in critical_timesteps:
        t = min(int(t), 999)
        alpha_bar_t = alphas_cumprod[t].float().to(device)
        sqrt_alpha = alpha_bar_t.sqrt()
        sqrt_one_minus_alpha = (1.0 - alpha_bar_t).sqrt()

        z_t = sqrt_alpha * z0 + sqrt_one_minus_alpha * eps
        timestep_tensor = torch.tensor([t], device=device, dtype=torch.long)

        features = extractor.extract(z_t.to(dtype=dtype), timestep_tensor, encoder_hidden)
        per_step_features.append(features)

    # 6. Average features across timesteps
    averaged_features = _average_feature_dicts(per_step_features)

    return averaged_features, per_step_features


# ---------------------------------------------------------------------------
# Batch version with sub-batching
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_diffusion_features_batch(
    unet: nn.Module,
    vae: nn.Module,
    scheduler_config: dict,
    text_encoder: nn.Module,
    tokenizer,
    images: torch.Tensor,             # [B, C, H, W] in [-1, 1]
    device: torch.device,
    extractor: UNetFeatureExtractor,
    critical_timesteps: List[int],
    sub_batch_size: int = 8,
) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, torch.Tensor]]]:
    """
    Batch version of extract_diffusion_features.

    Returns:
        averaged_features: {layer_name: [B, C, H, W]} averaged across timesteps
        per_step_features: list of feature dicts (one per timestep), each with batch dim B
    """
    B = images.shape[0]
    dtype = next(vae.parameters()).dtype

    # 1. VAE encode entire batch
    z0 = vae.encode(images.to(device, dtype=dtype)).latent_dist.mean * 0.18215

    # 2. Build alphas_cumprod
    beta_start = float(scheduler_config["beta_start"])
    beta_end = float(scheduler_config["beta_end"])
    T = int(scheduler_config["num_train_timesteps"])
    betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, T, dtype=torch.float64) ** 2
    alphas_cumprod = (1.0 - betas).cumprod(dim=0)

    # 3. Per-sample noise
    eps = torch.randn_like(z0)

    # 4. Unconditional text embedding
    text_input = tokenizer(
        [""], padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True, return_tensors="pt",
    )
    encoder_hidden_single = text_encoder(text_input.input_ids.to(device))[0]
    encoder_hidden_single = encoder_hidden_single.to(dtype=dtype)

    # 5. Extract features at each timestep, sub-batched
    per_step_features = []
    for t in critical_timesteps:
        t = min(int(t), 999)
        alpha_bar_t = alphas_cumprod[t].float().to(device)
        sqrt_alpha = alpha_bar_t.sqrt()
        sqrt_one_minus_alpha = (1.0 - alpha_bar_t).sqrt()

        z_t = sqrt_alpha * z0 + sqrt_one_minus_alpha * eps

        chunks = []
        for start in range(0, B, sub_batch_size):
            end = min(start + sub_batch_size, B)
            sb = end - start
            encoder_hidden = encoder_hidden_single.expand(sb, -1, -1)
            timestep_tensor = torch.tensor([t], device=device, dtype=torch.long)

            features = extractor.extract(
                z_t[start:end].to(dtype=dtype), timestep_tensor, encoder_hidden,
            )
            chunks.append(features)

        per_step_features.append(_concat_feature_dicts(chunks))

    # 6. Average across timesteps
    averaged_features = _average_feature_dicts(per_step_features)

    return averaged_features, per_step_features
