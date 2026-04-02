# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

DFD (Diffusion Feature Distillation) — uses Stable Diffusion's VAE + UNet as a "teacher" to adapt a standard ViT classifier (timm, pretrained on ImageNet-1k) at test time via relational knowledge distillation. No CLIP is used; the downstream model is a pure ViT with a classification head.

Core idea: construct a feature degradation curve from the diffusion forward process, locate critical timesteps, extract U-Net intermediate features at those timesteps, select the most informative layers via CKA, and distill spatial relationship structure into the ViT via relational distillation + anchor regularization.

## Run Commands

```bash
# Main TTA evaluation on ImageNet-C
python run_htta.py --corruption gaussian_noise --severity 5 --gpu 0

# Quick test with limited samples
python run_htta.py --corruption fog --severity 3 --gpu 0 --max_samples 100

# Override TTA steps
python run_htta.py --corruption contrast --severity 5 --gpu 0 --tta_steps 3
```

## Architecture (Pipeline Flow)

1. **VAE Encoding** (`weight_calculator.py`): Encode image x and augmented x̃ → z₀, z̃₀, compute latent distance d
2. **Feature Degradation Curve** (`weight_calculator.py`): Analytical w(t) = erf(γ_t · d) over T=1000 timesteps
3. **Critical Timestep Localization** (`find_t_reverse.py`): Smooth → derivative → threshold → [ts, te] → logSNR mapping → [ks, ke]
4. **Single-Path Feature Extraction** (`methods/unet_feature_extractor.py`): Forward diffuse to critical timesteps, extract conv features F_l from UNet
5. **CKA Layer Selection** (`methods/layer_selector.py`): Compute CKA(diffusion_layer, student_features) for each layer, select lowest-CKA top-N as most informative
6. **Relational Distillation + Anchor** (`methods/dual_channel_distill.py`): Spatial similarity matrices + KL divergence (L_rel), feature anchoring (L_anchor)
7. **Classification** (`htta_pipeline.py`): Standard ViT forward → logits → argmax

## Key Design Decisions

- **Student model**: timm `vit_base_patch16_224` (pretrained ImageNet-1k, 1000 classes)
- **Teacher**: SD 2.1 UNet intermediate features (frozen)
- **Episodic TTA**: Model resets to original weights after each sample
- **Relational distillation**: Spatial similarity structure (cosine similarity matrices) compared via KL divergence
- **Anchor loss**: EATA-inspired L2 regularization on CLS features to prevent decision boundary drift
- **CKA layer selection**: Lowest CKA layers are selected (most structurally different from student = most informative)
- **No CLIP**: This project does NOT use CLIP at all

## Key Module Relationships

- `methods/utils_diffusion.py` → SD model loading; all diffusion modules depend on this
- `weight_calculator.py` → `get_diffusion_weights_standard` computes feature degradation weight curves
- `find_t_reverse.py` → `locate_critical_steps_single` maps weight curve to critical timesteps
- `methods/unet_feature_extractor.py` → Hook-based conv feature capture from ResnetBlock2D outputs
- `methods/layer_selector.py` → `linear_cka` computes CKA scores, `select_critical_layers` picks lowest-CKA layers
- `methods/dual_channel_distill.py` → `compute_relational_distill_loss` (spatial similarity + KL), `compute_anchor_loss` (L2), `ViTStudentWrapper`
- `htta_pipeline.py` → `HTTAPipeline` orchestrates everything; per-sample adapt → classify → reset

## Loss Function

```
L = L_rel + λ_anchor * L_anchor

L_rel:    1/Np * Σ KL(softmax(S^T_i/τ) || softmax(S^S_i/τ))
          where S^T = F̂F̂^T, S^S = ĜĜ^T (spatial similarity matrices)
L_anchor: ||φ(x;θ) - φ(x;θ₀)||²  (CLS feature distance)
```

## Conventions

- SD 2.1 noise schedule: β_start=0.00085, β_end=0.012, T=1000, scaled_linear
- VAE latent scaling factor: 0.18215
- VAE preprocessing: Resize 512 → CenterCrop 512 → Normalize([0.5], [0.5])
- ViT preprocessing: Resize 224 → CenterCrop 224 → ImageNet normalize
- Dataset `__getitem__` returns `{"image": tensor, "label": int}`
- Configs in YAML, CLI args override
- All model/data paths are placeholders — update in config before running
