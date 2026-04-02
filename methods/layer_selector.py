"""
CKA-based Layer Selection
=========================
Uses Centered Kernel Alignment (CKA) as a unified criterion to select
the most informative diffusion layers for distillation.

Layers with the LOWEST average CKA score (most structurally different
from the student) are selected, as they may contain information not yet
captured by the current student representation.
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple


@torch.no_grad()
def linear_hsic(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """
    Hilbert-Schmidt Independence Criterion with linear kernel.
    HSIC(X, Y) = 1/(n-1)^2 * tr(X^T H_n X * Y^T H_n Y)

    Args:
        X: [n, d1]
        Y: [n, d2]
    Returns:
        scalar HSIC value
    """
    n = X.shape[0]
    if n < 2:
        return torch.tensor(0.0, device=X.device)

    # Centering: H_n X = X - mean(X)
    X_centered = X - X.mean(dim=0, keepdim=True)
    Y_centered = Y - Y.mean(dim=0, keepdim=True)

    # tr(X^T H X * Y^T H Y) = tr( (X_c^T X_c) * (Y_c^T Y_c) )
    # More efficient: ||X_c^T Y_c||_F^2
    # Because tr(A B) where A = X_c^T X_c, B = Y_c^T Y_c
    # = tr(X_c^T X_c Y_c^T Y_c) = ||X_c Y_c^T||_F^2 ... no
    # Actually: tr(A^T B) = sum(A * B) when A, B are symmetric
    # A = X_c^T X_c [d1, d1], B = Y_c^T Y_c [d2, d2] -- different sizes!
    # So we use: tr(X_c^T X_c * Y_c^T Y_c) is wrong for different dims.
    #
    # Correct formulation using kernel matrices:
    # K = X_c X_c^T [n, n], L = Y_c Y_c^T [n, n]
    # HSIC = 1/(n-1)^2 * tr(K L)
    K = X_centered @ X_centered.t()  # [n, n]
    L = Y_centered @ Y_centered.t()  # [n, n]

    hsic = (K * L).sum() / ((n - 1) ** 2)
    return hsic


@torch.no_grad()
def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    Linear Centered Kernel Alignment.
    CKA(X, Y) = HSIC(X, Y) / sqrt(HSIC(X, X) * HSIC(Y, Y))

    Args:
        X: [n, d1] feature matrix (e.g., diffusion layer features)
        Y: [n, d2] feature matrix (e.g., student model features)
    Returns:
        CKA score (float), higher = more similar structure
    """
    hsic_xy = linear_hsic(X, Y)
    hsic_xx = linear_hsic(X, X)
    hsic_yy = linear_hsic(Y, Y)

    denom = torch.sqrt(hsic_xx * hsic_yy).clamp(min=1e-10)
    cka = (hsic_xy / denom).item()
    return cka


@torch.no_grad()
def compute_layer_cka_scores(
    diffusion_features: Dict[str, torch.Tensor],
    student_features: torch.Tensor,
) -> Dict[str, float]:
    """
    Compute CKA score for each diffusion layer against the student features.

    For conv features [B, C, H, W]:
      - Interpolate to student spatial resolution if needed
      - Reshape to [N_p, C] where N_p = H*W (spatial positions)

    For token features [B, N, D]:
      - Reshape to [N, D]

    Student features should be [B, N_s, D_s] (patch tokens from ViT).

    Args:
        diffusion_features: {layer_name: tensor} from diffusion model
        student_features: [B, N_s, D_s] student patch tokens

    Returns:
        {layer_name: cka_score}
    """
    # Student: [B, N_s, D_s] -> average over batch -> [N_s, D_s]
    if student_features.dim() == 3:
        Y = student_features.mean(dim=0).float()  # [N_s, D_s]
    else:
        Y = student_features.float()

    N_s = Y.shape[0]  # number of spatial positions in student
    scores = {}

    for name, feat in diffusion_features.items():
        feat = feat.float()

        if feat.dim() == 4:
            # Conv feature: [B, C, H, W] -> interpolate -> reshape
            B, C, H, W = feat.shape
            # Determine target spatial size from student
            target_size = int(N_s ** 0.5)
            if H != target_size or W != target_size:
                feat = F.interpolate(
                    feat, size=(target_size, target_size),
                    mode="bilinear", align_corners=False,
                )
            # Average over batch, reshape to [N_p, C]
            feat_avg = feat.mean(dim=0)  # [C, H', W']
            X = feat_avg.reshape(feat_avg.shape[0], -1).t()  # [N_p, C]

        elif feat.dim() == 3:
            # Token feature: [B, N, D] -> average over batch -> [N, D]
            X = feat.mean(dim=0)  # [N, D]
            # Interpolate to match student spatial positions if needed
            if X.shape[0] != N_s:
                X = F.interpolate(
                    X.unsqueeze(0).unsqueeze(0),  # [1, 1, N, D]
                    size=(N_s, X.shape[1]),
                    mode="bilinear", align_corners=False,
                ).squeeze(0).squeeze(0)
        else:
            continue

        # Ensure matching spatial positions
        if X.shape[0] != Y.shape[0]:
            # Force match by interpolating X
            X = F.interpolate(
                X.unsqueeze(0).t().unsqueeze(0),  # reshape for interpolation
                size=N_s, mode="linear", align_corners=False,
            ).squeeze(0).squeeze(0).t()

        scores[name] = linear_cka(X, Y)

    return scores


@torch.no_grad()
def compute_avg_cka_scores(
    diffusion_features_per_step: List[Dict[str, torch.Tensor]],
    student_features: torch.Tensor,
) -> Dict[str, float]:
    """
    Average CKA scores over multiple timesteps.

    S_CKA(l) = 1/(k_e - k_s + 1) * sum_{k=k_s}^{k_e} CKA(X_l^k, Y)

    Args:
        diffusion_features_per_step: list of feature dicts, one per timestep
        student_features: [B, N_s, D_s] student patch tokens

    Returns:
        {layer_name: avg_cka_score}
    """
    if len(diffusion_features_per_step) == 0:
        return {}

    # Compute CKA for each timestep
    all_scores = []
    for features in diffusion_features_per_step:
        scores = compute_layer_cka_scores(features, student_features)
        all_scores.append(scores)

    # Average over timesteps
    all_layer_names = set()
    for s in all_scores:
        all_layer_names.update(s.keys())

    avg_scores = {}
    for name in all_layer_names:
        vals = [s[name] for s in all_scores if name in s]
        if vals:
            avg_scores[name] = sum(vals) / len(vals)

    return avg_scores


def select_critical_layers(
    cka_scores: Dict[str, float],
    top_k: int = 4,
) -> List[str]:
    """
    Select top-k layers with LOWEST CKA scores.

    Lower CKA means the diffusion layer's representation structure differs more
    from the student model, which may expose complementary information.

    Args:
        cka_scores: {layer_name: avg_cka_score}
        top_k: number of layers to select

    Returns:
        selected layer names (sorted by CKA ascending)
    """
    sorted_layers = sorted(cka_scores.items(), key=lambda x: x[1])
    selected = [name for name, _ in sorted_layers[:top_k]]
    return selected
