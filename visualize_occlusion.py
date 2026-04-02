"""快速可视化 GaussianOcclusion 的遮挡效果"""
import torch
from torchvision import transforms
from PIL import Image
import os
import glob

from dataset.augmentation import GaussianOcclusion


def main():
    # ============ 在这里修改参数 ============
    data_dir = r"E:\数据图\n02123159"   # 数据集目录
    sigma_ratio = 0.8                   # 高斯遮挡强度：越小越集中于中心，越大越覆盖全图
    max_images = 1                     # 处理图片数量
    # ========================================

    # 收集图片
    img_paths = sorted(glob.glob(os.path.join(data_dir, "*.JPEG")))
    if not img_paths:
        img_paths = sorted(glob.glob(os.path.join(data_dir, "*.jpg")))
    if not img_paths:
        img_paths = sorted(glob.glob(os.path.join(data_dir, "*.png")))
    if not img_paths:
        print(f"No images found in {data_dir}")
        return

    img_paths = img_paths[:max_images]
    print(f"Found {len(img_paths)} images, processing with sigma_ratio={sigma_ratio}")

    # VAE 预处理（与 pipeline 一致）
    vae_transform = transforms.Compose([
        transforms.Resize(512),
        transforms.CenterCrop(512),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    aug = GaussianOcclusion(sigma_ratio=sigma_ratio, color='mean')

    save_dir = r"D:\work2\ACMMM26\experment"
    os.makedirs(save_dir, exist_ok=True)

    def denorm(t):
        return (t * 0.5 + 0.5).clamp(0, 1)

    for i, img_path in enumerate(img_paths):
        name = os.path.splitext(os.path.basename(img_path))[0]
        pil_img = Image.open(img_path)
        img_tensor = vae_transform(pil_img)  # [C, H, W]
        img_aug = aug(img_tensor)             # [C, H, W]

        out_orig = transforms.ToPILImage()(denorm(img_tensor))
        out_aug = transforms.ToPILImage()(denorm(img_aug))

        orig_path = os.path.join(save_dir, f"{name}_yuantu.pdf")
        aug_path = os.path.join(save_dir, f"{name}_zhengtai.pdf")
        out_orig.save(orig_path)
        out_aug.save(aug_path)
        print(f"[{i+1}/{len(img_paths)}] {name} -> {orig_path}, {aug_path}")

    print("Done!")


if __name__ == "__main__":
    main()
