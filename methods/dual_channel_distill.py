"""
Diffusion Feature Distillation — Loss Functions
=================================================
Three-component loss for test-time adaptation:

1. Entropy Minimization (L_ent) — PRIMARY:
   - Directly adapts to distribution shift by encouraging confident predictions
   - L_ent = -1/B Σ Σ p_c log p_c

2. Relational Distillation (L_rel) — AUXILIARY:
   - Guides update direction using diffusion model's semantic structure
   - S^T = F̂ F̂^T, S^S = Ĝ Ĝ^T  (spatial similarity matrices)
   - L_rel = 1/N_p Σ KL(softmax(S^T_i/τ) || softmax(S^S_i/τ))

3. Feature Anchor Loss (L_anchor) — REGULARIZER:
   - Prevents adapted representations from drifting too far
   - L_anchor = ||φ(x;θ) - φ(x;θ₀)||²

Total: L = L_ent + λ_rel * L_rel + λ_anchor * L_anchor
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import copy


# ============================================================
# 1. Entropy Minimization Loss (primary TTA objective)
# ============================================================

def compute_entropy_loss(logits: torch.Tensor) -> torch.Tensor:
    """
    Shannon entropy of the softmax prediction distribution.
    Minimizing entropy encourages confident predictions, which is the
    core mechanism for adapting to distribution shift at test time.

    L_ent = -1/B Σ_i Σ_c p_{i,c} log p_{i,c}

    Args:
        logits: [B, C] raw classification logits

    Returns:
        L_ent scalar loss
    """
    p = F.softmax(logits, dim=-1)
    log_p = F.log_softmax(logits, dim=-1)
    entropy = -(p * log_p).sum(dim=-1)  # [B]
    return entropy.mean()


# ============================================================
# 2. Relational Distillation Loss (auxiliary)
# ============================================================

def compute_relational_distill_loss(
    teacher_features: Dict[str, torch.Tensor],
    student_tokens: torch.Tensor,
    selected_layers: List[str],
    patch_h: int,
    patch_w: int,
    tau: float = 0.1,
) -> torch.Tensor:
    """
    Relational distillation via spatial similarity structure matching.

    For each selected layer:
      1. Interpolate teacher feature to student spatial resolution (N_p = patch_h * patch_w)
      2. Flatten to F ∈ R^{N_p × D_T}, G ∈ R^{N_p × D_S}
      3. L2-normalize along feature dimension
      4. Compute spatial similarity: S^T = F̂ F̂^T, S^S = Ĝ Ĝ^T  (both N_p × N_p)
      5. KL divergence on softmax-normalized rows

    Args:
        teacher_features: {layer_name: [B, C, H, W]} diffusion conv features
        student_tokens:   [B, N, D_s] student ViT patch tokens (no CLS)
        selected_layers:  names of selected diffusion layers
        patch_h, patch_w: student patch grid size (e.g., 14×14)
        tau: temperature for softmax

    Returns:
        L_rel scalar loss
    """
    N_p = patch_h * patch_w
    device = student_tokens.device

    # Student spatial similarity matrix
    # student_tokens: [B, N_p, D_s]
    G = student_tokens.float()  # [B, N_p, D_s]
    G_norm = F.normalize(G, dim=-1)  # L2 normalize along feature dim
    S_student = torch.bmm(G_norm, G_norm.transpose(1, 2))  # [B, N_p, N_p]

    # Accumulate loss across selected layers
    losses = []
    for name in selected_layers:
        if name not in teacher_features:
            continue
        feat = teacher_features[name].float()  # [B, C, H, W]

        # Interpolate to student patch grid
        feat = F.interpolate(
            feat, size=(patch_h, patch_w),
            mode="bilinear", align_corners=False,
        )
        B, C, H, W = feat.shape
        # Reshape to [B, N_p, D_T]
        F_t = feat.permute(0, 2, 3, 1).reshape(B, N_p, C)

        # L2 normalize along feature dim
        F_norm = F.normalize(F_t, dim=-1)
        # Spatial similarity matrix: [B, N_p, N_p]
        S_teacher = torch.bmm(F_norm, F_norm.transpose(1, 2))

        # KL divergence on softmax-normalized rows
        # softmax(S_i / τ) for each row i
        p_teacher = F.softmax(S_teacher / tau, dim=-1)  # [B, N_p, N_p]
        log_q_student = F.log_softmax(S_student / tau, dim=-1)  # [B, N_p, N_p]

        # KL(p || q) = Σ p * (log p - log q)
        kl = F.kl_div(log_q_student, p_teacher, reduction="none")  # [B, N_p, N_p]
        # Average over rows and batch: 1/N_p * Σ KL per row
        loss = kl.sum(dim=-1).mean()  # mean over batch and rows
        losses.append(loss)

    if not losses:
        return torch.tensor(0.0, device=device, requires_grad=True)

    return torch.stack(losses).mean()


# ============================================================
# 2. Feature Anchor Loss (EATA-inspired)
# ============================================================

def compute_anchor_loss(
    current_features: torch.Tensor,
    original_features: torch.Tensor,
) -> torch.Tensor:
    """
    L_anchor = ||φ(x;θ) - φ(x;θ₀)||²

    Constrains adapted representations to stay close to the original,
    preventing decision boundary drift.

    Args:
        current_features:  [B, D] global representation from current model (θ)
        original_features: [B, D] global representation from original model (θ₀)

    Returns:
        L_anchor scalar loss
    """
    return F.mse_loss(current_features, original_features.detach())


# ============================================================
# 3. ViT Student Feature Extraction (timm ViT)
# ============================================================

class ViTStudentWrapper(nn.Module):
    """
    Wraps a timm ViT model to extract:
      - Last-layer patch tokens (for relational distillation)
      - Global CLS representation (for anchor loss)

    Compatible with timm's VisionTransformer (vit_base_patch16_224 etc.).
    """

    def __init__(self, vit_model: nn.Module):
        super().__init__()
        self.vit = vit_model
        self._patch_tokens = None
        self._cls_features = None
        self._hook_handles = []
        self._setup_hooks()

    def _setup_hooks(self):
        """Hook into the last transformer block of timm ViT."""
        blocks = self.vit.blocks
        last_block = blocks[-1]

        # Hook for patch tokens: output of the last block
        def token_hook(module, input, output):
            # output: [B, seq_len, D], seq_len = 1 (CLS) + N (patches)
            self._cls_features = output[:, 0, :]   # [B, D] CLS token
            self._patch_tokens = output[:, 1:, :]   # [B, N, D] patch tokens

        self._hook_handles.append(last_block.register_forward_hook(token_hook))

    def get_patch_tokens(self) -> Optional[torch.Tensor]:
        """Returns [B, N, D] patch tokens from last layer (excluding CLS)."""
        return self._patch_tokens

    def get_cls_features(self) -> Optional[torch.Tensor]:
        """Returns [B, D] CLS token features (global representation before head)."""
        return self._cls_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ViT, returns classification logits."""
        return self.vit(x)

    def remove_hooks(self):
        for h in self._hook_handles:
            h.remove()


# ============================================================
# 3b. ResNet Student Feature Extraction (timm ResNet)
# ============================================================

class ResNetStudentWrapper(nn.Module):
    """
    Wraps a timm ResNet model to extract:
      - layer4 spatial features (for relational distillation)
      - Global-average-pooled features (for anchor loss)

    Compatible with timm's ResNet (resnet50, etc.).
    Architecture alignment: both U-Net teacher and ResNet student produce
    conv feature maps, enabling natural spatial comparison.
    """

    def __init__(self, resnet_model: nn.Module):
        super().__init__()
        self.model = resnet_model
        self._spatial_features = None   # [B, C, H, W] from layer4
        self._global_features = None    # [B, C] after global avg pool
        self._hook_handles = []
        self._setup_hooks()

    def _setup_hooks(self):
        """Hook into layer4 of timm ResNet."""
        # timm ResNet: model.layer4 is the last residual stage
        layer4 = self.model.layer4

        def spatial_hook(module, input, output):
            # output: [B, 2048, H, W] (e.g., [B, 2048, 7, 7] for 224x224 input)
            self._spatial_features = output
            # Global average pool for anchor loss
            self._global_features = output.mean(dim=[2, 3])  # [B, 2048]

        self._hook_handles.append(layer4.register_forward_hook(spatial_hook))

    def get_patch_tokens(self) -> Optional[torch.Tensor]:
        """Returns [B, N_p, C] spatial features reshaped as token sequence.
        For ResNet-50 with 224 input: [B, 49, 2048] (7x7 spatial grid).
        """
        if self._spatial_features is None:
            return None
        B, C, H, W = self._spatial_features.shape
        return self._spatial_features.permute(0, 2, 3, 1).reshape(B, H * W, C)

    def get_cls_features(self) -> Optional[torch.Tensor]:
        """Returns [B, C] global representation (GAP of layer4) for anchor loss."""
        return self._global_features

    def get_spatial_size(self) -> Tuple[int, int]:
        """Returns (H, W) of the spatial feature map from layer4."""
        if self._spatial_features is not None:
            return self._spatial_features.shape[2], self._spatial_features.shape[3]
        return 7, 7  # default for 224x224 input

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ResNet, returns classification logits."""
        return self.model(x)

    def remove_hooks(self):
        for h in self._hook_handles:
            h.remove()


# ============================================================
# 3c. Unified factory for student wrapper
# ============================================================

def create_student_wrapper(model: nn.Module, backbone: str):
    """Create the appropriate student wrapper based on backbone name."""
    if "vit" in backbone.lower():
        return ViTStudentWrapper(model)
    elif "resnet" in backbone.lower():
        return ResNetStudentWrapper(model)
    else:
        raise ValueError(f"Unsupported backbone for student wrapper: {backbone}")


# ============================================================
# 4. Optimizer Setup — trainable parameters for TTA
# ============================================================

def setup_tta_optimizer(
    model: nn.Module,
    backbone: str,
    lr_ln: float = 1e-4,
    lr_sa: float = 1e-5,
    full_finetune_resnet: bool = False,
    lr_backbone: Optional[float] = None,
) -> Tuple[torch.optim.Optimizer, List[str], List[str]]:
    """
    Create optimizer with trainable parameter groups for TTA.

    For ViT:
      - Group 0: LayerNorm parameters
      - Group 1: Self-attention parameters qkv, proj

    For ResNet:
      - Group 0: BatchNorm parameters (affine weight + bias)
    """
    # Freeze all first
    for param in model.parameters():
        param.requires_grad_(False)

    if "vit" in backbone.lower():
        return _setup_vit_optimizer(model, lr_ln, lr_sa)
    elif "resnet" in backbone.lower():
        return _setup_resnet_optimizer(
            model,
            lr_ln,
            full_finetune=full_finetune_resnet,
            lr_backbone=lr_backbone,
        )
    else:
        raise ValueError(f"Unsupported backbone for optimizer: {backbone}")


def _setup_vit_optimizer(
    vit_model: nn.Module,
    lr_ln: float,
    lr_sa: float,
) -> Tuple[torch.optim.Optimizer, List[str], List[str]]:
    """ViT TTA optimizer: LayerNorm + Self-attention params."""
    ln_params = []
    sa_params = []
    ln_names = []
    sa_names = []

    for name, module in vit_model.named_modules():
        if isinstance(module, nn.LayerNorm):
            for pname, param in module.named_parameters():
                full_name = f"{name}.{pname}"
                param.requires_grad_(True)
                ln_params.append(param)
                ln_names.append(full_name)

    for name, module in vit_model.named_modules():
        module_cls_name = module.__class__.__name__
        if module_cls_name == "Attention":
            for pname, param in module.named_parameters():
                full_name = f"{name}.{pname}"
                if param not in ln_params:
                    param.requires_grad_(True)
                    sa_params.append(param)
                    sa_names.append(full_name)

    optimizer = torch.optim.Adam([
        {"params": ln_params, "lr": lr_ln},
        {"params": sa_params, "lr": lr_sa},
    ])

    return optimizer, ln_names, sa_names


def _setup_resnet_optimizer(
    resnet_model: nn.Module,
    lr_bn: float,
    full_finetune: bool = False,
    lr_backbone: Optional[float] = None,
) -> Tuple[torch.optim.Optimizer, List[str], List[str]]:
    """ResNet TTA optimizer: BN affine only or full-parameter fine-tuning."""
    if full_finetune:
        backbone_lr = lr_bn if lr_backbone is None else lr_backbone
        trainable_names = []
        params = []
        for name, param in resnet_model.named_parameters():
            param.requires_grad_(True)
            params.append(param)
            trainable_names.append(name)

        optimizer = torch.optim.Adam([
            {"params": params, "lr": backbone_lr},
        ])

        return optimizer, trainable_names, []

    bn_params = []
    bn_names = []

    for name, module in resnet_model.named_modules():
        if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
            for pname, param in module.named_parameters():
                full_name = f"{name}.{pname}"
                param.requires_grad_(True)
                bn_params.append(param)
                bn_names.append(full_name)

    optimizer = torch.optim.Adam([
        {"params": bn_params, "lr": lr_bn},
    ])

    return optimizer, bn_names, []


# ============================================================
# 5. Model State Management (episodic TTA)
# ============================================================

class ModelStateManager:
    """Save and restore model and optimizer state for episodic TTA."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ):
        self.original_state = copy.deepcopy(model.state_dict())
        self.original_optimizer_state = (
            copy.deepcopy(optimizer.state_dict()) if optimizer is not None else None
        )
        self.model = model
        self.optimizer = optimizer

    def reset(self):
        """Restore model parameters and optimizer moments to their initial state."""
        self.model.load_state_dict(self.original_state)
        if self.optimizer is not None and self.original_optimizer_state is not None:
            self.optimizer.load_state_dict(self.original_optimizer_state)
