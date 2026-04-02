"""
DFD (Diffusion Feature Distillation) Pipeline
==============================================
Downstream recognition model: standard ViT or ResNet (timm), NOT CLIP.
Architecture-aligned dual backbone:
  - SD 2.1 U-Net → ResNet-50 (conv ↔ conv)
  - SD 2.1 U-Net → ViT-B/16  (also supported)

Flow per sample:
  1. Augment image → image_aug (normal distribution occlusion) [for timestep selection only]
  2. Compute feature degradation curve w_t, locate critical timesteps [k_s, k_e]
  3. Single-path diffusion feature extraction at critical timesteps
  4. CKA-based layer selection (lowest CKA = most informative)
  5. Relational distillation (spatial similarity + KL) + anchor loss
  6. Classify with adapted model, then reset
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np
import copy
from typing import Dict, List, Optional, Tuple
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

from methods.utils_diffusion import get_sd_model, get_scheduler_config
from methods.unet_feature_extractor import (
    UNetFeatureExtractor,
    extract_diffusion_features,
    extract_diffusion_features_batch,
)
from methods.layer_selector import (
    compute_layer_cka_scores,
    compute_avg_cka_scores,
    select_critical_layers,
)
from methods.dual_channel_distill import (
    compute_entropy_loss,
    compute_relational_distill_loss,
    compute_anchor_loss,
    create_student_wrapper,
    setup_tta_optimizer,
    ModelStateManager,
)
from weight_calculator import (
    get_diffusion_weights_standard,
    compute_vae_latent_distance,
    compute_vae_latent_distance_batch,
)
from find_t_reverse import locate_critical_steps_single
from dataset.augmentation import GaussianOcclusion


# Standard ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class HTTAPipeline:
    """Full DFD test-time adaptation pipeline with ViT or ResNet classifier."""

    def __init__(self, cfg: dict, device: str = "cuda"):
        self.cfg = cfg
        self.device = device

        # ---------- 1. Load classifier (student / downstream model) ----------
        backbone = cfg.get("backbone", "vit_base_patch16_224")
        self.backbone = backbone
        self.is_vit = "vit" in backbone.lower()
        local_backbone_path = cfg.get("local_backbone_path", None)
        if local_backbone_path:
            import os
            # 支持相对路径（相对于项目根目录）
            if not os.path.isabs(local_backbone_path):
                local_backbone_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), local_backbone_path)
            print(f"Loading model: {backbone} from local: {local_backbone_path}")
            self.model = timm.create_model(backbone, pretrained=False, num_classes=1000).to(device)
            if local_backbone_path.endswith(".safetensors"):
                from safetensors.torch import load_file
                state_dict = load_file(local_backbone_path)
            else:
                state_dict = torch.load(local_backbone_path, map_location=device)
            self.model.load_state_dict(state_dict, strict=False)
        else:
            print(f"Loading model: {backbone} (pretrained on ImageNet-1k)...")
            self.model = timm.create_model(backbone, pretrained=True).to(device)
        self.model.eval()
        self.num_classes = self.model.num_classes  # 1000 for ImageNet

        # Spatial grid for distillation
        if self.is_vit:
            self.student_dim = self.model.embed_dim  # 768 for ViT-B/16
            self.patch_h = self.patch_w = cfg.get("image_size", 224) // self.model.patch_embed.patch_size[0]  # 14
        else:
            # ResNet: layer4 output is 7x7 for 224 input
            self.student_dim = 2048  # resnet50 layer4 channels
            self.patch_h = self.patch_w = cfg.get("image_size", 224) // 32  # 7

        # Student wrapper for feature / global representation extraction
        self.student = create_student_wrapper(self.model, backbone)

        # Frozen source model for true anchor regularization.
        self.source_model = copy.deepcopy(self.model).to(device)
        self.source_model.eval()
        for p in self.source_model.parameters():
            p.requires_grad_(False)
        self.source_student = create_student_wrapper(self.source_model, backbone)

        # ViT preprocessing (standard ImageNet normalization)
        image_size = cfg.get("image_size", 224)
        self.vit_transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        # ---------- 2. Load Stable Diffusion (teacher backbone) ----------
        sd_args = {
            "version": cfg["sd_version"],
            "dtype": cfg.get("dtype", "float16"),
            "log_root": cfg.get("log_root", "./model"),
            "local_model_path": cfg.get("local_model_path", None),
        }
        self.sd_args = sd_args
        self.scheduler_config = get_scheduler_config(sd_args)

        print(f"Loading Stable Diffusion {cfg['sd_version']}...")
        vae, tokenizer, text_encoder, unet, scheduler, pipe = get_sd_model(sd_args)

        self.vae = vae.to(device).eval()
        self.unet = unet.to(device).eval()
        self.text_encoder = text_encoder.to(device).eval()
        self.tokenizer = tokenizer
        self.scheduler = scheduler

        # Freeze all diffusion components
        for m in [self.vae, self.unet, self.text_encoder]:
            for p in m.parameters():
                p.requires_grad_(False)

        # ---------- 3. Feature extractor (hooks on UNet) ----------
        self.extractor = UNetFeatureExtractor(self.unet)

        # ---------- 4. Augmentation (normal distribution occlusion) ----------
        self.augmentation = GaussianOcclusion(
            sigma_ratio=cfg.get("sigma_ratio", 0.33),
            color="mean",
        )

        # ---------- 5. VAE preprocessing ----------
        self.vae_transform = transforms.Compose([
            transforms.Resize(512, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(512),
            transforms.Lambda(lambda img: img.convert("RGB")),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

        # ---------- 6. Optimizer + state manager ----------
        self.optimizer, self.ln_names, self.sa_names = setup_tta_optimizer(
            self.model,
            backbone=self.backbone,
            lr_ln=cfg.get("lr_ln", 1e-4),
            lr_sa=cfg.get("lr_sa", 1e-5),
            full_finetune_resnet=cfg.get("full_finetune_resnet", False),
            lr_backbone=cfg.get("lr_backbone", None),
        )
        self.state_manager = ModelStateManager(self.model, self.optimizer)

        # ---------- 7. TTA config ----------
        self.tta_steps = cfg.get("tta_steps", 1)
        self.lambda_rel = cfg.get("lambda_rel", 0.1)
        self.lambda_anchor = cfg.get("lambda_anchor", 0.1)
        self.tau = cfg.get("tau", 0.1)
        self.top_k_layers = cfg.get("top_k_layers", 4)
        self.num_inference_steps = cfg.get("num_inference_steps", 50)
        self.sampler_type = cfg.get("sampler_type", "DDIM")

        # ---------- 8. Batch / online TTA config ----------
        self.batch_size = cfg.get("batch_size", 64)
        self.online_mode = cfg.get("online_mode", True)
        self.unet_sub_batch = cfg.get("unet_sub_batch", 8)
        self.grad_clip_norm = cfg.get("grad_clip_norm", 1.0)

        print(f"Student dim={self.student_dim}, patch_grid={self.patch_h}x{self.patch_w}, "
              f"classes={self.num_classes}")
        print(f"TTA: steps={self.tta_steps}, λ_rel={self.lambda_rel}, "
              f"λ_anchor={self.lambda_anchor}, τ={self.tau}, top_k={self.top_k_layers}")
        print(f"Trainable LN params: {len(self.ln_names)}, SA params: {len(self.sa_names)}")

    # ================================================================
    # Compute critical timestep via feature degradation curve
    # ================================================================
    @torch.no_grad()
    def _compute_critical_timestep(
        self, image_vae: torch.Tensor, image_aug_vae: torch.Tensor,
    ) -> Tuple[int, List[int]]:
        """
        Returns:
            t_e: forward-space boundary timestep
            critical_timesteps: list of sampler timesteps in [ks, ke] for multi-step averaging
        """
        img = image_vae if image_vae.dim() == 4 else image_vae.unsqueeze(0)
        img_aug = image_aug_vae if image_aug_vae.dim() == 4 else image_aug_vae.unsqueeze(0)

        weights, ds = get_diffusion_weights_standard(
            self.sd_args,
            weight_type="tif",
            vae=self.vae,
            images=img,
            images_aug=img_aug,
            device=self.device,
        )
        tif_weights = weights[0]  # [T]

        critical_info = locate_critical_steps_single(
            tif_weights,
            num_inference_steps=self.num_inference_steps,
            sampler_type=self.sampler_type,
        )

        t_e = critical_info["forward_t_range"][1]
        critical_timesteps = critical_info["critical_timesteps"].tolist()
        return min(t_e, 999), critical_timesteps

    # ================================================================
    # Get student features for CKA / anchor (no_grad)
    # ================================================================
    @torch.no_grad()
    def _get_student_features(self, images_vit: torch.Tensor) -> torch.Tensor:
        """Get ViT patch tokens for CKA computation. Returns [B, N, D]."""
        self.model.eval()
        _ = self.student(images_vit)
        return self.student.get_patch_tokens().detach()

    # ================================================================
    # Get original model features for anchor loss
    # ================================================================
    @torch.no_grad()
    def _get_original_cls_features(self, images_vit: torch.Tensor) -> torch.Tensor:
        """Get features from the frozen source model for anchor loss."""
        self.source_model.eval()
        _ = self.source_student(images_vit)
        return self.source_student.get_cls_features().detach().clone()

    # ================================================================
    # Core: adapt + classify single sample
    # ================================================================
    def adapt_and_classify(self, image_pil) -> Tuple[int, torch.Tensor]:
        """
        Full TTA for one test sample.

        Args:
            image_pil: PIL Image

        Returns:
            (predicted_class_index, logits)
        """
        # ------- Preprocessing -------
        image_vae = self.vae_transform(image_pil).to(self.device)
        image_aug_vae = self.augmentation(image_vae.unsqueeze(0)).squeeze(0)
        image_vit = self.vit_transform(image_pil).to(self.device)

        # ------- Step 1: Critical timestep (feature degradation curve) -------
        t_e, critical_timesteps = self._compute_critical_timestep(image_vae, image_aug_vae)

        if not critical_timesteps:
            critical_timesteps = [t_e]

        # ------- Step 2: Single-path diffusion feature extraction -------
        avg_features, per_step_features = extract_diffusion_features(
            unet=self.unet,
            vae=self.vae,
            scheduler_config=self.scheduler_config,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            image=image_vae.unsqueeze(0),
            device=self.device,
            extractor=self.extractor,
            critical_timesteps=critical_timesteps,
        )

        # ------- Step 3: CKA-based layer selection -------
        student_tokens = self._get_student_features(image_vit.unsqueeze(0))

        cka_scores = compute_avg_cka_scores(per_step_features, student_tokens)
        selected_layers = select_critical_layers(cka_scores, top_k=self.top_k_layers)

        teacher_features = {k: v for k, v in avg_features.items() if k in selected_layers}

        # ------- Step 4: Get original CLS features for anchor loss -------
        original_cls = self._get_original_cls_features(image_vit.unsqueeze(0))

        # ------- Step 5: Adaptation (gradient steps) -------
        self.model.eval()
        for step in range(self.tta_steps):
            self.optimizer.zero_grad()

            # Forward through ViT (with hooks)
            logits = self.student(image_vit.unsqueeze(0))
            student_tokens_grad = self.student.get_patch_tokens()
            current_cls = self.student.get_cls_features()

            if student_tokens_grad is None:
                break

            # Entropy minimization (primary TTA loss)
            loss_ent = compute_entropy_loss(logits)

            # Relational distillation loss (auxiliary)
            loss_rel = compute_relational_distill_loss(
                teacher_features, student_tokens_grad, selected_layers,
                self.patch_h, self.patch_w, tau=self.tau,
            )

            # Anchor loss (regularizer)
            loss_anchor = compute_anchor_loss(current_cls, original_cls)

            loss = loss_ent + self.lambda_rel * loss_rel + self.lambda_anchor * loss_anchor

            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for group in self.optimizer.param_groups for p in group["params"]],
                    max_norm=self.grad_clip_norm,
                )
                self.optimizer.step()

        # ------- Step 6: Classification (adapted ViT) -------
        self.model.eval()
        with torch.no_grad():
            logits = self.model(image_vit.unsqueeze(0))
            pred = logits.argmax(dim=-1).item()

        # ------- Step 7: Reset only in episodic mode -------
        if not self.online_mode:
            self.state_manager.reset()

        return pred, logits.squeeze(0)

    # ================================================================
    # Full evaluation loop
    # ================================================================
    def _get_eval_indices(
        self,
        dataset,
        max_samples: Optional[int] = None,
    ) -> List[int]:
        """Use a deterministic random subset so small-sample eval is not class-ordered."""
        n_total = len(dataset.samples)
        if max_samples is None or max_samples >= n_total:
            return list(range(n_total))

        rng = np.random.default_rng(self.cfg.get("seed", 42))
        return rng.choice(n_total, size=max_samples, replace=False).tolist()

    def evaluate(
        self,
        dataset,
        max_samples: Optional[int] = None,
    ) -> Dict:
        """
        Run episodic TTA evaluation.

        Args:
            dataset: ImageNetCDataset (with .samples attribute)
            max_samples: limit evaluation

        Returns:
            dict with accuracy, correct, total, per_class_acc
        """
        from PIL import Image

        correct = 0
        total = 0
        class_correct = {}
        class_total = {}

        eval_indices = self._get_eval_indices(dataset, max_samples)
        n = len(eval_indices)

        for sample_idx in eval_indices:
            img_path, label = dataset.samples[sample_idx]
            image_pil = Image.open(img_path).convert("RGB")

            pred, _ = self.adapt_and_classify(image_pil)

            if pred == label:
                correct += 1
                class_correct[label] = class_correct.get(label, 0) + 1
            class_total[label] = class_total.get(label, 0) + 1
            total += 1

            if total % 100 == 0:
                print(f"  [{total}/{n}] running acc: {correct / total * 100:.2f}%")

        accuracy = correct / total if total > 0 else 0.0
        per_class_acc = {}
        for c in class_total:
            if class_total[c] > 0:
                per_class_acc[c] = class_correct.get(c, 0) / class_total[c]

        return {
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
            "per_class_acc": per_class_acc,
        }

    # ================================================================
    # Baseline: classify without adaptation
    # ================================================================
    @torch.no_grad()
    def baseline_evaluate(
        self,
        dataset,
        max_samples: Optional[int] = None,
    ) -> Dict:
        """Standard ViT inference without any adaptation."""
        from PIL import Image

        self.model.eval()
        correct = 0
        total = 0

        eval_indices = self._get_eval_indices(dataset, max_samples)
        n = len(eval_indices)

        for sample_idx in eval_indices:
            img_path, label = dataset.samples[sample_idx]
            image_pil = Image.open(img_path).convert("RGB")
            image_vit = self.vit_transform(image_pil).unsqueeze(0).to(self.device)

            logits = self.model(image_vit)
            pred = logits.argmax(dim=-1).item()

            if pred == label:
                correct += 1
            total += 1

            if total % 500 == 0:
                print(f"  [{total}/{n}] baseline acc: {correct / total * 100:.2f}%")

        return {
            "accuracy": correct / total if total > 0 else 0.0,
            "correct": correct,
            "total": total,
        }

    # ================================================================
    # Batch TTA: adapt + classify a batch of samples (online mode)
    # ================================================================
    def _preprocess_batch_images(
        self,
        image_pil_list: list,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert a list of PIL images into VAE and classifier inputs."""
        vae_tensors, vit_tensors = [], []
        for img in image_pil_list:
            vae_tensors.append(self.vae_transform(img))
            vit_tensors.append(self.vit_transform(img))

        images_vae = torch.stack(vae_tensors).to(self.device)
        images_vit = torch.stack(vit_tensors).to(self.device)
        return images_vae, images_vit

    def _adapt_batch(
        self,
        image_pil_list: list,
    ) -> None:
        """Accumulate one batch update without producing evaluation predictions."""
        images_vae, images_vit = self._preprocess_batch_images(image_pil_list)

        # Augmentation (for timestep selection only)
        images_aug_vae = self.augmentation(images_vae)

        # ------- Step 2: Batch critical timestep -------
        t_e_shared, critical_timesteps_shared = self._compute_batch_critical_timestep(
            images_vae, images_aug_vae,
        )

        if not critical_timesteps_shared:
            critical_timesteps_shared = [t_e_shared]

        # ------- Step 3: Batch diffusion feature extraction (single-path) -------
        avg_features, per_step_features = extract_diffusion_features_batch(
            unet=self.unet,
            vae=self.vae,
            scheduler_config=self.scheduler_config,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            images=images_vae,
            device=self.device,
            extractor=self.extractor,
            critical_timesteps=critical_timesteps_shared,
            sub_batch_size=self.unet_sub_batch,
        )

        # ------- Step 4: CKA-based layer selection -------
        student_tokens = self._get_student_features(images_vit)
        cka_scores = compute_avg_cka_scores(per_step_features, student_tokens)
        selected_layers = select_critical_layers(cka_scores, top_k=self.top_k_layers)

        teacher_features = {k: v for k, v in avg_features.items() if k in selected_layers}

        # ------- Step 5: Get original CLS features for anchor loss -------
        original_cls = self._get_original_cls_features(images_vit)

        # ------- Step 6: Batch adaptation (gradient steps) -------
        self.model.eval()
        for step in range(self.tta_steps):
            self.optimizer.zero_grad()

            logits = self.student(images_vit)
            student_tokens_grad = self.student.get_patch_tokens()
            current_cls = self.student.get_cls_features()

            if student_tokens_grad is None:
                break

            # Entropy minimization (primary TTA loss)
            loss_ent = compute_entropy_loss(logits)

            # Relational distillation loss (auxiliary)
            loss_rel = compute_relational_distill_loss(
                teacher_features, student_tokens_grad, selected_layers,
                self.patch_h, self.patch_w, tau=self.tau,
            )

            # Anchor loss (regularizer)
            loss_anchor = compute_anchor_loss(current_cls, original_cls)

            loss = loss_ent + self.lambda_rel * loss_rel + self.lambda_anchor * loss_anchor

            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for group in self.optimizer.param_groups for p in group["params"]],
                    max_norm=self.grad_clip_norm,
                )
                self.optimizer.step()

    def adapt_and_classify_batch(
        self, image_pil_list: list,
    ) -> Tuple[List[int], torch.Tensor]:
        """
        Batch TTA for B test samples using batch-median timestep strategy.

        Args:
            image_pil_list: list of PIL Images, length B

        Returns:
            (predictions: list of int, logits: [B, num_classes])
        """
        self._adapt_batch(image_pil_list)

        _, images_vit = self._preprocess_batch_images(image_pil_list)

        # ------- Batch classification (adapted model) -------
        self.model.eval()
        with torch.no_grad():
            logits = self.model(images_vit)
            preds = logits.argmax(dim=-1).tolist()

        # ------- Step 8: Reset only in episodic mode -------
        if not self.online_mode:
            self.state_manager.reset()

        return preds, logits

    # ================================================================
    # Helpers for batch mode
    # ================================================================
    @torch.no_grad()
    def _compute_batch_critical_timestep(
        self, images_vae: torch.Tensor, images_aug_vae: torch.Tensor,
    ) -> Tuple[int, List[int]]:
        """
        Compute batch-level critical timestep via median latent distance.

        Flow:
          1. Batch VAE encode → per-sample latent distances
          2. d_median = median(distances)
          3. Compute feature degradation curve from d_median
          4. locate_critical_steps → t_e, critical_timesteps
        """
        from weight_calculator import compute_tif_weights_standard

        ds = compute_vae_latent_distance_batch(
            self.vae, images_vae, images_aug_vae, device=self.device,
        )
        d_median = float(np.median(ds))

        w = compute_tif_weights_standard(self.sd_args, d=d_median)

        info = locate_critical_steps_single(
            w,
            num_inference_steps=self.num_inference_steps,
            sampler_type=self.sampler_type,
        )

        t_e_shared = min(info["forward_t_range"][1], 999)
        critical_timesteps_shared = info["critical_timesteps"].tolist()

        return t_e_shared, critical_timesteps_shared

    # ================================================================
    # Batch evaluation loop
    # ================================================================
    def evaluate_batch(
        self,
        dataset,
        max_samples: Optional[int] = None,
    ) -> Dict:
        """
        Run batch TTA evaluation using batch_size.

        Args:
            dataset: dataset with .samples attribute [(path, label), ...]
            max_samples: limit evaluation

        Returns:
            dict with top1, top5, correct, total
        """
        from PIL import Image

        samples = dataset.samples if hasattr(dataset, "samples") else None
        if samples is None:
            raise ValueError("Dataset must have .samples attribute for batch evaluation")

        self.state_manager.reset()

        eval_indices = self._get_eval_indices(dataset, max_samples)
        n = len(eval_indices)

        # ------- Phase 1: adapt on the whole domain -------
        seen = 0
        for batch_start in range(0, n, self.batch_size):
            batch_indices = eval_indices[batch_start: batch_start + self.batch_size]
            batch_images = []

            for sample_idx in batch_indices:
                img_path, _ = samples[sample_idx]
                batch_images.append(Image.open(img_path).convert("RGB"))

            self._adapt_batch(batch_images)
            seen += len(batch_indices)

            if seen % (self.batch_size * 5) == 0 or seen >= n:
                print(f"  [adapt {seen}/{n}] domain adaptation in progress")

        # ------- Phase 2: evaluate with the final adapted model -------
        correct = 0
        correct_top5 = 0
        total = 0

        for batch_start in range(0, n, self.batch_size):
            batch_indices = eval_indices[batch_start: batch_start + self.batch_size]
            batch_images = []
            batch_labels = []

            for sample_idx in batch_indices:
                img_path, label = samples[sample_idx]
                batch_images.append(Image.open(img_path).convert("RGB"))
                batch_labels.append(label)

            _, images_vit = self._preprocess_batch_images(batch_images)
            self.model.eval()
            with torch.no_grad():
                logits = self.model(images_vit)
                preds = logits.argmax(dim=-1).tolist()

            for i, (pred, label) in enumerate(zip(preds, batch_labels)):
                if pred == label:
                    correct += 1
                top5_preds = logits[i].topk(5).indices.tolist()
                if label in top5_preds:
                    correct_top5 += 1
                total += 1

            if total % (self.batch_size * 5) == 0 or total >= n:
                print(f"  [{total}/{n}] top1={correct/total*100:.2f}% "
                      f"top5={correct_top5/total*100:.2f}%")

        return {
            "accuracy": correct / total if total > 0 else 0.0,
            "top1": correct / total if total > 0 else 0.0,
            "top5": correct_top5 / total if total > 0 else 0.0,
            "correct": correct,
            "total": total,
        }

    def cleanup(self):
        """Release hooks and resources."""
        self.extractor.remove_hooks()
        self.student.remove_hooks()
        self.source_student.remove_hooks()
