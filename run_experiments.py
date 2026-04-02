"""
HTTA Unified Experiment Runner
===============================
Supports all 5 experiment types: normal, mix_shifts, bs1, label_shifts, spurious

Usage:
    # 1. Mild Setting — normal (single-domain TTA, 15 corruptions individually)
    python run_experiments.py --config configs/normal.yaml --gpu 0

    # 2. Wild Setting — mix_shifts (all 15 corruptions concatenated & shuffled)
    python run_experiments.py --config configs/mix_shifts.yaml --gpu 0

    # 3. Wild Setting — bs1 (single sample adaptation, lr doubled)
    python run_experiments.py --config configs/bs1.yaml --gpu 0

    # 4. Wild Setting — label_shifts (imbalanced label distribution)
    python run_experiments.py --config configs/label_shifts.yaml --corruption gaussian_noise --gpu 0
    python run_experiments.py --config configs/label_shifts.yaml --corruption gaussian_noise --imbalance_ratio 1000 --gpu 0

    # 5. Biased Setting — spurious (Waterbirds / ColoredMNIST)
    python run_experiments.py --config configs/spurious_waterbirds.yaml --gpu 0
    python run_experiments.py --config configs/spurious_coloredmnist.yaml --gpu 0

    # Optional overrides
    python run_experiments.py --config configs/normal.yaml --gpu 0 --max_samples 100 --tta_steps 3
"""

import os
import argparse
import yaml
import torch
import logging
import numpy as np
from datetime import datetime
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Subset

from dataset.imagenet_c import ImageNetCDataset, CORRUPTIONS
from htta_pipeline import HTTAPipeline


# ========================================================================
# Data Loading Helpers
# ========================================================================

def load_normal_datasets(cfg, corruption=None):
    """Load ImageNet-C datasets for normal / bs1 experiments.
    If corruption is specified, load only that one; otherwise load all 15.
    Returns list of (corruption_name, dataset) tuples.
    """
    root = cfg["imagenet_c_root"]
    severity = cfg.get("severity", 5)
    corruptions = [corruption] if corruption else cfg.get("corruptions", CORRUPTIONS)
    datasets = []
    for corr in corruptions:
        ds = ImageNetCDataset(root, corr, severity)
        max_n = cfg.get("samples_per_domain")
        if max_n and max_n < len(ds):
            ds = Subset(ds, list(range(max_n)))
        datasets.append((corr, ds))
    return datasets


def load_mix_shifts_dataset(cfg):
    """Concatenate all 15 corruptions into one shuffled dataset."""
    root = cfg["imagenet_c_root"]
    severity = cfg.get("severity", 5)
    corruptions = cfg.get("corruptions", CORRUPTIONS)
    all_datasets = []
    for corr in corruptions:
        ds = ImageNetCDataset(root, corr, severity)
        max_n = cfg.get("samples_per_domain")
        if max_n and max_n < len(ds):
            ds = Subset(ds, list(range(max_n)))
        all_datasets.append(ds)
    combined = ConcatDataset(all_datasets)
    return combined


def load_label_shifts_dataset(cfg, corruption):
    """Load ImageNet-C with pre-generated label-shift sampling indices."""
    root = cfg["imagenet_c_root"]
    severity = cfg.get("severity", 5)
    base_ds = ImageNetCDataset(root, corruption, severity)

    # Load pre-generated index file
    index_dir = cfg.get("label_shift_index_dir", "")
    seed = cfg.get("seed", 42)
    total = cfg.get("total_samples", 100000)
    ir = cfg.get("imbalance_ratio", 500000)
    index_file = os.path.join(
        index_dir,
        f"seed{seed}_total_{total}_ir_{ir}_class_order_shuffle_yes.npy",
    )

    if os.path.exists(index_file):
        indices = np.load(index_file)
        print(f"Loaded label-shift indices from {index_file}, len={len(indices)}")
        ds = Subset(base_ds, indices.tolist())
    else:
        print(f"WARNING: Index file not found: {index_file}")
        print(f"Falling back to first {total} samples (no label shift applied)")
        n = min(total, len(base_ds))
        ds = Subset(base_ds, list(range(n)))

    return ds


def load_spurious_dataset(cfg):
    """Load Waterbirds or ColoredMNIST dataset for spurious correlation evaluation.
    Returns (dataset, group_labels) where group_labels[i] is the group id (0-3).
    """
    spurious_type = cfg.get("spurious_dataset", "waterbirds")

    if spurious_type == "waterbirds":
        return _load_waterbirds(cfg)
    elif spurious_type == "coloredmnist":
        return _load_coloredmnist(cfg)
    else:
        raise ValueError(f"Unknown spurious dataset: {spurious_type}")


def _load_waterbirds(cfg):
    """Load Waterbirds test set with group annotations.

    Expected directory structure:
        {waterbirds_root}/
            metadata.csv          — columns: img_filename, y, place, split, group
            images/               — image files

    Groups:  0=LL(landbird+land), 1=LS(landbird+sea),
             2=SL(seabird+land),  3=SS(seabird+sea)
    """
    import csv

    root = cfg["waterbirds_root"]
    metadata_path = os.path.join(root, "metadata.csv")
    assert os.path.exists(metadata_path), f"metadata.csv not found at {root}"

    samples = []   # (img_path, label)
    groups = []    # group id per sample

    with open(metadata_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # split: 0=train, 1=val, 2=test
            if int(row["split"]) != 2:
                continue
            img_path = os.path.join(root, row["img_filename"])
            label = int(row["y"])
            place = int(row["place"])
            # group = label * 2 + place
            group = int(row.get("group", label * 2 + place))
            samples.append((img_path, label))
            groups.append(group)

    ds = _ListDataset(samples)
    print(f"Waterbirds test: {len(samples)} samples, 4 groups")
    return ds, groups


def _load_coloredmnist(cfg):
    """Load ColoredMNIST test set with group annotations.

    Expected directory structure:
        {coloredmnist_root}/
            test/
                images/           — image files
                labels.npy        — binary labels (N,)
                groups.npy        — group ids 0-3 (N,)
                filenames.npy     — ordered filenames (N,)
    """
    root = cfg["coloredmnist_root"]
    test_dir = os.path.join(root, "test")

    labels = np.load(os.path.join(test_dir, "labels.npy"))
    groups = np.load(os.path.join(test_dir, "groups.npy"))
    filenames = np.load(os.path.join(test_dir, "filenames.npy"))

    img_dir = os.path.join(test_dir, "images")
    samples = []
    for fname, lbl in zip(filenames, labels):
        samples.append((os.path.join(img_dir, str(fname)), int(lbl)))

    ds = _ListDataset(samples)
    print(f"ColoredMNIST test: {len(samples)} samples, 4 groups")
    return ds, groups.tolist()


class _ListDataset:
    """Minimal dataset wrapper for (path, label) list."""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        return {"image": image, "label": label}


# ========================================================================
# Evaluation Helpers (batch mode)
# ========================================================================

def _resolve_samples(dataset):
    """Extract (path, label) list from a dataset or Subset."""
    if hasattr(dataset, "samples"):
        return dataset.samples
    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        base_samples = dataset.dataset.samples
        return [base_samples[i] for i in dataset.indices]
    return None


def evaluate_single_dataset(pipeline, dataset, max_samples=None, shuffle=False):
    """Run batch TTA on a single dataset using pipeline.adapt_and_classify_batch."""
    samples = _resolve_samples(dataset)
    if samples is None:
        return _evaluate_iter(pipeline, dataset, max_samples)

    n = len(samples)
    if max_samples:
        n = min(n, max_samples)

    order = list(range(n))
    if shuffle:
        np.random.shuffle(order)

    batch_size = pipeline.batch_size
    correct = 0
    correct_top5 = 0
    total = 0

    for batch_start in range(0, n, batch_size):
        batch_end = min(batch_start + batch_size, n)
        batch_images = []
        batch_labels = []
        for idx in order[batch_start:batch_end]:
            img_path, label = samples[idx]
            batch_images.append(Image.open(img_path).convert("RGB"))
            batch_labels.append(label)

        preds, logits = pipeline.adapt_and_classify_batch(batch_images)

        for i, (pred, label) in enumerate(zip(preds, batch_labels)):
            if pred == label:
                correct += 1
            top5_preds = logits[i].topk(5).indices.tolist()
            if label in top5_preds:
                correct_top5 += 1
            total += 1

        if total % (batch_size * 5) == 0 or batch_end >= n:
            print(f"  [{total}/{n}] top1={correct/total*100:.2f}% top5={correct_top5/total*100:.2f}%")

    return {
        "top1": correct / total if total > 0 else 0.0,
        "top5": correct_top5 / total if total > 0 else 0.0,
        "correct": correct,
        "total": total,
    }


def _evaluate_iter(pipeline, dataset, max_samples=None):
    """Evaluate ConcatDataset by iterating items and collecting into batches."""
    n = len(dataset)
    if max_samples:
        n = min(n, max_samples)

    batch_size = pipeline.batch_size
    correct = 0
    correct_top5 = 0
    total = 0

    for batch_start in range(0, n, batch_size):
        batch_end = min(batch_start + batch_size, n)
        batch_images = []
        batch_labels = []

        for idx in range(batch_start, batch_end):
            item = dataset[idx]
            img = item["image"]
            if isinstance(img, Image.Image):
                batch_images.append(img)
            else:
                # Try loading from ConcatDataset
                if hasattr(dataset, "datasets"):
                    path, lbl = _get_concat_sample(dataset, idx)
                    batch_images.append(Image.open(path).convert("RGB"))
                    batch_labels.append(lbl)
                    continue
                else:
                    continue
            batch_labels.append(item["label"])

        if not batch_images:
            continue

        preds, logits = pipeline.adapt_and_classify_batch(batch_images)

        for i, (pred, label) in enumerate(zip(preds, batch_labels)):
            if pred == label:
                correct += 1
            top5_preds = logits[i].topk(5).indices.tolist()
            if label in top5_preds:
                correct_top5 += 1
            total += 1

        if total % (batch_size * 5) == 0 or batch_end >= n:
            print(f"  [{total}/{n}] top1={correct/total*100:.2f}% top5={correct_top5/total*100:.2f}%")

    return {
        "top1": correct / total if total > 0 else 0.0,
        "top5": correct_top5 / total if total > 0 else 0.0,
        "correct": correct,
        "total": total,
    }


def evaluate_spurious(pipeline, dataset, groups, max_samples=None):
    """Evaluate with per-group accuracy using batch processing."""
    samples = dataset.samples
    n = len(samples)
    if max_samples:
        n = min(n, max_samples)

    batch_size = pipeline.batch_size
    group_correct = {g: 0 for g in range(4)}
    group_total = {g: 0 for g in range(4)}

    for batch_start in range(0, n, batch_size):
        batch_end = min(batch_start + batch_size, n)
        batch_images = []
        batch_labels = []
        batch_groups = []

        for idx in range(batch_start, batch_end):
            img_path, label = samples[idx]
            batch_images.append(Image.open(img_path).convert("RGB"))
            batch_labels.append(label)
            batch_groups.append(groups[idx])

        preds, logits = pipeline.adapt_and_classify_batch(batch_images)

        for pred, label, group in zip(preds, batch_labels, batch_groups):
            if pred == label:
                group_correct[group] += 1
            group_total[group] += 1

        total = sum(group_total.values())
        if total % (batch_size * 5) == 0 or batch_end >= n:
            correct = sum(group_correct.values())
            print(f"  [{total}/{n}] avg_acc={correct/total*100:.2f}%")

    group_acc = {}
    group_names = ["LL", "LS", "SL", "SS"]
    for g in range(4):
        if group_total[g] > 0:
            group_acc[group_names[g]] = group_correct[g] / group_total[g]
        else:
            group_acc[group_names[g]] = 0.0

    avg_acc = sum(group_acc.values()) / len(group_acc)
    worst_group_acc = min(group_acc.values())

    return {
        "group_acc": group_acc,
        "avg_acc": avg_acc,
        "worst_group_acc": worst_group_acc,
        "group_correct": group_correct,
        "group_total": group_total,
    }


# ========================================================================
# Experiment Runners
# ========================================================================

def run_normal(cfg, pipeline, args):
    """Mild Setting: evaluate each corruption individually, then average."""
    datasets = load_normal_datasets(cfg, corruption=args.corruption)
    all_results = {}

    for corr_name, ds in datasets:
        print(f"\n{'='*60}")
        print(f"Corruption: {corr_name}")
        print(f"{'='*60}")
        logging.info(f"Evaluating corruption: {corr_name}")

        result = evaluate_single_dataset(
            pipeline, ds,
            max_samples=args.max_samples,
            shuffle=cfg.get("shuffle", True),
        )
        all_results[corr_name] = result
        print(f"  Top-1: {result['top1']*100:.2f}%  Top-5: {result['top5']*100:.2f}%")
        logging.info(f"{corr_name}: top1={result['top1']*100:.2f}%, top5={result['top5']*100:.2f}%")

    # Average over all corruptions
    if len(all_results) > 1:
        avg_top1 = np.mean([r["top1"] for r in all_results.values()])
        avg_top5 = np.mean([r["top5"] for r in all_results.values()])
        print(f"\n{'='*60}")
        print(f"Average over {len(all_results)} corruptions:")
        print(f"  Top-1: {avg_top1*100:.2f}%  Top-5: {avg_top5*100:.2f}%")
        print(f"{'='*60}")
        logging.info(f"Average: top1={avg_top1*100:.2f}%, top5={avg_top5*100:.2f}%")

    return all_results


def run_mix_shifts(cfg, pipeline, args):
    """Wild Setting: all corruptions mixed and shuffled."""
    print("Loading mixed-shifts dataset (15 corruptions concatenated)...")
    dataset = load_mix_shifts_dataset(cfg)
    print(f"Total samples: {len(dataset)}")

    result = _evaluate_iter(pipeline, dataset, max_samples=args.max_samples)

    print(f"\nMix-Shifts Result:")
    print(f"  Top-1: {result['top1']*100:.2f}%  Top-5: {result['top5']*100:.2f}%")
    logging.info(f"Mix-shifts: top1={result['top1']*100:.2f}%, top5={result['top5']*100:.2f}%")
    return result


def _get_concat_sample(concat_dataset, idx):
    """Get (path, label) from a ConcatDataset by global index."""
    dataset_idx = 0
    offset = idx
    for ds in concat_dataset.datasets:
        if offset < len(ds):
            if hasattr(ds, "samples"):
                return ds.samples[offset]
            elif hasattr(ds, "dataset") and hasattr(ds.dataset, "samples"):
                # Subset
                real_idx = ds.indices[offset]
                return ds.dataset.samples[real_idx]
            break
        offset -= len(ds)
        dataset_idx += 1
    raise IndexError(f"Index {idx} out of range for ConcatDataset")


def run_bs1(cfg, pipeline, args):
    """Wild Setting: single sample adaptation (same structure as normal, lr already doubled in config)."""
    return run_normal(cfg, pipeline, args)


def run_label_shifts(cfg, pipeline, args):
    """Wild Setting: label distribution shift with pre-generated indices."""
    corruption = args.corruption or "gaussian_noise"
    corruptions = [corruption] if args.corruption else cfg.get("corruptions", CORRUPTIONS)

    all_results = {}
    ir = args.imbalance_ratio or cfg.get("imbalance_ratio", 500000)
    cfg["imbalance_ratio"] = ir
    print(f"Imbalance ratio: {ir}")

    for corr in corruptions:
        print(f"\n{'='*60}")
        print(f"Label-Shifts — Corruption: {corr}, IR: {ir}")
        print(f"{'='*60}")

        ds = load_label_shifts_dataset(cfg, corr)
        print(f"Samples: {len(ds)}")

        result = evaluate_single_dataset(
            pipeline, ds,
            max_samples=args.max_samples,
            shuffle=False,  # pre-defined order
        )
        all_results[corr] = result
        print(f"  Top-1: {result['top1']*100:.2f}%  Top-5: {result['top5']*100:.2f}%")
        logging.info(f"label_shifts/{corr}/ir{ir}: top1={result['top1']*100:.2f}%")

    if len(all_results) > 1:
        avg_top1 = np.mean([r["top1"] for r in all_results.values()])
        print(f"\nAverage Top-1: {avg_top1*100:.2f}%")

    return all_results


def run_spurious(cfg, pipeline, args):
    """Biased Setting: Waterbirds or ColoredMNIST with group evaluation."""
    dataset, groups = load_spurious_dataset(cfg)
    spurious_type = cfg.get("spurious_dataset", "waterbirds")

    print(f"\n{'='*60}")
    print(f"Spurious Correlation — {spurious_type}")
    print(f"{'='*60}")

    result = evaluate_spurious(pipeline, dataset, groups, max_samples=args.max_samples)

    group_names = ["LL", "LS", "SL", "SS"]
    print(f"\nPer-Group Accuracy:")
    for g in group_names:
        acc = result["group_acc"].get(g, 0.0)
        n = result["group_total"].get(group_names.index(g), 0)
        print(f"  {g}: {acc*100:.2f}% (n={n})")
    print(f"\nAverage Accuracy:     {result['avg_acc']*100:.2f}%")
    print(f"Worst-Group Accuracy: {result['worst_group_acc']*100:.2f}%")

    logging.info(f"spurious/{spurious_type}: avg={result['avg_acc']*100:.2f}%, "
                 f"worst={result['worst_group_acc']*100:.2f}%")
    return result


# ========================================================================
# Main
# ========================================================================

EXPERIMENT_RUNNERS = {
    "normal": run_normal,
    "mix_shifts": run_mix_shifts,
    "bs1": run_bs1,
    "label_shifts": run_label_shifts,
    "spurious": run_spurious,
}


def main():
    parser = argparse.ArgumentParser(description="HTTA Unified Experiment Runner")
    parser.add_argument("--config", required=True, type=str, help="Path to experiment config YAML")
    parser.add_argument("--gpu", default="0", type=str)
    parser.add_argument("--corruption", default=None, type=str,
                        help="Single corruption to test (normal/bs1/label_shifts only)")
    parser.add_argument("--max_samples", default=None, type=int,
                        help="Limit samples per dataset for quick testing")
    parser.add_argument("--tta_steps", default=None, type=int,
                        help="Override TTA gradient steps per sample")
    parser.add_argument("--imbalance_ratio", default=None, type=int,
                        help="Override imbalance ratio (label_shifts only)")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    with open(args.config, "r") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    if args.tta_steps is not None:
        cfg["tta_steps"] = args.tta_steps

    exp_type = cfg.get("exp_type", "normal")
    assert exp_type in EXPERIMENT_RUNNERS, (
        f"Unknown exp_type '{exp_type}'. Choose from: {list(EXPERIMENT_RUNNERS.keys())}"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Logging
    os.makedirs("log", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"log/htta_{exp_type}_{timestamp}.txt"
    logging.basicConfig(
        filename=log_file, level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    print("=" * 60)
    print("HTTA — Hybrid Test-Time Adaptation")
    print("=" * 60)
    print(f"Experiment:     {exp_type}")
    print(f"GPU:            {args.gpu} ({device})")
    print(f"Config:         {args.config}")
    print(f"Backbone:       {cfg.get('backbone', 'vit_base_patch16_224')}")
    print(f"SD version:     {cfg['sd_version']}")
    print(f"TTA steps:      {cfg.get('tta_steps', 1)}")
    print(f"Batch size:     {cfg.get('batch_size', 64)}")
    print(f"Online mode:    {cfg.get('online_mode', True)}")
    print(f"UNet sub-batch: {cfg.get('unet_sub_batch', 8)}")
    print(f"lr_ln:          {cfg.get('lr_ln', 0.0001)}")
    print(f"lr_sa:          {cfg.get('lr_sa', 0.00001)}")
    print(f"Log file:       {log_file}")
    print("=" * 60)
    logging.info(f"Config: {cfg}")

    # Build pipeline
    pipeline = HTTAPipeline(cfg, device=device)

    # Run experiment
    runner = EXPERIMENT_RUNNERS[exp_type]
    results = runner(cfg, pipeline, args)

    print(f"\nLog saved to {log_file}")
    pipeline.cleanup()


if __name__ == "__main__":
    main()
