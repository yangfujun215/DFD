"""
HTTA Main Entry Point — Test-Time Adaptation on ImageNet-C
============================================================
Downstream model: standard ViT-B/16 (timm, pretrained on ImageNet-1k)

Usage:
    python run_htta.py --corruption gaussian_noise --severity 5 --gpu 0
    python run_htta.py --corruption fog --severity 3 --gpu 1 --max_samples 1000

All 15 corruption types:
    gaussian_noise, shot_noise, impulse_noise,
    defocus_blur, glass_blur, motion_blur, zoom_blur,
    snow, frost, fog, brightness,
    contrast, elastic_transform, pixelate, jpeg_compression
"""

import os
import argparse
import yaml
import torch
import logging
from datetime import datetime

from dataset.imagenet_c import load_imagenet_c, CORRUPTIONS
from htta_pipeline import HTTAPipeline


def main():
    # ========== Argument Parsing ==========
    parser = argparse.ArgumentParser(description="HTTA: Test-Time Adaptation on ImageNet-C")
    parser.add_argument("--config", default="configs/htta_config.yaml", type=str)
    parser.add_argument("--corruption", default="gaussian_noise", type=str,
                        choices=CORRUPTIONS, help="Corruption type")
    parser.add_argument("--severity", default=5, type=int, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--gpu", default="0", type=str)
    parser.add_argument("--max_samples", default=None, type=int,
                        help="Max samples to evaluate (None = full dataset)")
    parser.add_argument("--tta_steps", default=None, type=int,
                        help="Override number of TTA gradient steps per sample")
    args = parser.parse_args()

    # ========== GPU ==========
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # ========== Load Config ==========
    with open(args.config, "r") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    # CLI overrides
    cfg["corruption"] = args.corruption
    cfg["severity"] = args.severity
    if args.tta_steps is not None:
        cfg["tta_steps"] = args.tta_steps

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ========== Logging ==========
    os.makedirs("log", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"log/htta_{args.corruption}_s{args.severity}_{timestamp}.txt"
    logging.basicConfig(
        filename=log_file, level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    print("=" * 60)
    print("HTTA — Hybrid Test-Time Adaptation")
    print("=" * 60)
    print(f"GPU:            {args.gpu} ({device})")
    print(f"Corruption:     {args.corruption}")
    print(f"Severity:       {args.severity}")
    print(f"Backbone:       {cfg.get('backbone', 'vit_base_patch16_224')}")
    print(f"SD version:     {cfg['sd_version']}")
    print(f"TTA steps:      {cfg.get('tta_steps', 1)}")
    print(f"Log file:       {log_file}")
    print("=" * 60)
    logging.info(f"Config: {cfg}")

    # ========== Build Pipeline ==========
    pipeline = HTTAPipeline(cfg, device=device)

    # ========== Load ImageNet-C ==========
    imagenet_c_root = cfg.get("imagenet_c_root", "/path/to/ImageNet-C")
    dataset, _ = load_imagenet_c(
        root=imagenet_c_root,
        corruption=args.corruption,
        severity=args.severity,
        transform=None,
        batch_size=cfg.get("batch_size", 32),
        num_workers=0,
        shuffle=False,
    )

    n_classes = len(dataset.classes)
    print(f"\nDataset: ImageNet-C / {args.corruption} / severity={args.severity}")
    print(f"Classes: {n_classes}, Samples: {len(dataset)}")
    logging.info(f"Classes: {n_classes}, Samples: {len(dataset)}")

    # ========== Baseline (ViT without adaptation) ==========
    print(f"\n--- Baseline ({cfg.get('backbone', 'model')}, no adaptation) ---")
    baseline = pipeline.baseline_evaluate(dataset, max_samples=args.max_samples)
    baseline_acc = baseline["accuracy"] * 100
    print(f"Baseline accuracy: {baseline_acc:.2f}% "
          f"({baseline['correct']}/{baseline['total']})")
    logging.info(f"Baseline accuracy: {baseline_acc:.2f}%")

    # ========== HTTA (with adaptation) ==========
    print("\n--- HTTA (with adaptation) ---")
    use_batch_tta = cfg.get("online_mode", True) and cfg.get("batch_size", 1) > 1
    if use_batch_tta:
        print(f"Mode:           two-phase domain TTA (batch_size={cfg.get('batch_size', 1)})")
        print("                phase 1 = adapt on all batches, phase 2 = evaluate final model")
        results = pipeline.evaluate_batch(dataset, max_samples=args.max_samples)
    else:
        print("Mode:           episodic / single-sample TTA")
        results = pipeline.evaluate(dataset, max_samples=args.max_samples)
    htta_acc = results["accuracy"] * 100
    print(f"\nHTTA accuracy: {htta_acc:.2f}% ({results['correct']}/{results['total']})")
    logging.info(f"HTTA accuracy: {htta_acc:.2f}%")
    if "top5" in results:
        print(f"HTTA top-5:    {results['top5'] * 100:.2f}%")
        logging.info(f"HTTA top-5: {results['top5'] * 100:.2f}%")

    # ========== Summary ==========
    delta = htta_acc - baseline_acc
    print("\n" + "=" * 60)
    print(f"{'Method':<25} {'Accuracy':>10}")
    print("-" * 60)
    print(f"{(cfg.get('backbone', 'model') + ' (no adaptation)'):<25} {baseline_acc:>9.2f}%")
    print(f"{(cfg.get('backbone', 'model') + ' + HTTA'):<25} {htta_acc:>9.2f}%")
    print(f"{'Δ Improvement':<25} {delta:>+9.2f}%")
    print("=" * 60)
    print(f"Log saved to {log_file}")
    logging.info(f"Improvement: {delta:+.2f}%")

    # Cleanup
    pipeline.cleanup()


if __name__ == "__main__":
    main()
