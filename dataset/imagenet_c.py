"""
ImageNet-C Dataset Loader
=========================
Standard ImageNet-C directory structure:
  root/{corruption_type}/{severity}/{class_folder}/{image_files}
  e.g., root/gaussian_noise/5/n01440764/ILSVRC2012_val_00000293.JPEG
"""

import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Callable, List


CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]

# ImageNet class folder → label index mapping
# (standard: sort folder names alphabetically, assign 0..999)


class ImageNetCDataset(Dataset):
    """
    ImageNet-C dataset.

    Args:
        root:       Path to ImageNet-C root directory
        corruption: Corruption type (e.g., "gaussian_noise")
        severity:   Severity level (1-5)
        transform:  Image transform / preprocessing
    """

    def __init__(
        self,
        root: str,
        corruption: str,
        severity: int = 5,
        transform: Optional[Callable] = None,
    ):
        self.root = root
        self.corruption = corruption
        self.severity = severity
        self.transform = transform

        self.data_dir = os.path.join(root, corruption, str(severity))
        assert os.path.isdir(self.data_dir), (
            f"ImageNet-C directory not found: {self.data_dir}\n"
            f"Expected structure: {{root}}/{{corruption}}/{{severity}}/{{class_folders}}/..."
        )

        # Build class list (sorted folder names)
        self.classes = sorted([
            d for d in os.listdir(self.data_dir)
            if os.path.isdir(os.path.join(self.data_dir, d))
        ])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        # Build sample list
        self.samples = []
        for cls_name in self.classes:
            cls_dir = os.path.join(self.data_dir, cls_name)
            cls_idx = self.class_to_idx[cls_name]
            for fname in sorted(os.listdir(cls_dir)):
                if fname.lower().endswith((".jpeg", ".jpg", ".png", ".bmp")):
                    self.samples.append((os.path.join(cls_dir, fname), cls_idx))

        print(f"ImageNet-C: {corruption}/severity={severity}, "
              f"{len(self.classes)} classes, {len(self.samples)} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return {"image": image, "label": label}


def load_imagenet_c(
    root: str,
    corruption: str,
    severity: int = 5,
    transform: Optional[Callable] = None,
    batch_size: int = 1,
    num_workers: int = 4,
    shuffle: bool = False,
):
    """
    Convenience loader.

    Returns:
        dataset, dataloader
    """
    dataset = ImageNetCDataset(root, corruption, severity, transform)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=True,
    )
    return dataset, loader
