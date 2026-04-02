"""
伪 Grad-CAM 热力图生成器（无需深度学习模型）
=============================================
基于显著性检测 + 中心高斯先验，批量生成类似 Grad-CAM 的热力图。

输入目录: /home/yfj/htta/waterbird_complete95_forest2water2/138.Tree_Swallow
输出目录: /home/yfj/htta/relitu

依赖安装:
  pip install opencv-python matplotlib numpy

使用方式:
  python grad_cam_heatmap.py
"""

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")  # 无GUI环境使用Agg后端
import matplotlib.pyplot as plt
import os
import glob

# ===================== 路径配置 =====================
INPUT_DIR  = "/home/yfj/htta/waterbird_complete95_forest2water2/001.Black_footed_Albatross"
OUTPUT_DIR = "/home/yfj/htta/relitu"

# ===================== 参数配置 =====================
SIGMA_RATIO   = 0.25    # 高斯核标准差与图像尺寸的比例（越小越集中于中心）
ALPHA         = 0.5     # 热力图叠加透明度 (0~1)
GAMMA         = 1.5     # 热力图对比度增强指数（越大对比度越强）
SALIENCY_BLUR = 0.03    # 显著性图高斯模糊系数
COLORMAP      = cv2.COLORMAP_JET  # 颜色映射方案


def compute_saliency(img_bgr):
    """
    基于 Lab 颜色空间的频率调谐显著性检测。
    像素颜色与全图均值的欧氏距离越大，显著性越高。
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_mean = lab[:, :, 0].mean()
    a_mean = lab[:, :, 1].mean()
    b_mean = lab[:, :, 2].mean()

    saliency = np.sqrt(
        (lab[:, :, 0] - l_mean) ** 2 +
        (lab[:, :, 1] - a_mean) ** 2 +
        (lab[:, :, 2] - b_mean) ** 2
    )

    # 轻微模糊去噪
    h, w = img_bgr.shape[:2]
    blur_sigma = min(h, w) * SALIENCY_BLUR
    saliency = cv2.GaussianBlur(saliency, (0, 0), sigmaX=blur_sigma)

    return saliency


def compute_center_gaussian(h, w, sigma_ratio=SIGMA_RATIO):
    """
    生成中心高斯先验权重，使热力图偏向图像中心区域。
    """
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2.0, h / 2.0
    sigma_x = w * sigma_ratio
    sigma_y = h * sigma_ratio
    gaussian = np.exp(-(
        (x - cx) ** 2 / (2 * sigma_x ** 2) +
        (y - cy) ** 2 / (2 * sigma_y ** 2)
    ))
    return gaussian


def generate_heatmap(image_path):
    """
    为单张图片生成伪 Grad-CAM 热力图。

    返回:
        img_rgb  : np.ndarray (H, W, 3) - 原始图片 RGB
        heatmap  : np.ndarray (H, W)    - 归一化热力图 [0, 1]
        overlay  : np.ndarray (H, W, 3) - 热力图叠加到原图 RGB
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_bgr.shape[:2]

    # 1. 显著性检测
    saliency = compute_saliency(img_bgr)

    # 2. 中心高斯先验
    gaussian = compute_center_gaussian(h, w)

    # 3. 融合：显著性 × 中心先验
    combined = saliency * gaussian

    # 4. 归一化
    combined = combined - combined.min()
    if combined.max() > 0:
        combined = combined / combined.max()

    # 5. 对比度增强
    heatmap = np.power(combined, GAMMA)
    heatmap = heatmap / (heatmap.max() + 1e-8)

    # 6. 叠加热力图到原图
    overlay = apply_heatmap(img_rgb, heatmap)

    return img_rgb, heatmap, overlay


def apply_heatmap(image, heatmap, alpha=ALPHA, colormap=COLORMAP):
    """
    将热力图以 JET 颜色叠加到原始图像上。
    """
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = np.float32(heatmap_color) * alpha + np.float32(image) * (1 - alpha)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return overlay


def save_single(image_path, output_dir):
    """
    处理单张图片，保存三种结果：叠加图、纯热力图、对比图。
    """
    basename = os.path.splitext(os.path.basename(image_path))[0]

    img_rgb, heatmap, overlay = generate_heatmap(image_path)

    # 1. 保存叠加图（最常用）
    overlay_path = os.path.join(output_dir, f"{basename}_overlay.jpg")
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    cv2.imwrite(overlay_path, overlay_bgr)

    # # 2. 保存纯热力图
    # heatmap_path = os.path.join(output_dir, f"{basename}_heatmap.jpg")
    # heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), COLORMAP)
    # cv2.imwrite(heatmap_path, heatmap_color)

    # 3. 保存对比图（原图 | 叠加图 并排）
    compare_path = os.path.join(output_dir, f"{basename}_compare.jpg")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img_rgb)
    axes[0].set_title("Original", fontsize=13)
    axes[0].axis("off")
    axes[1].imshow(overlay)
    axes[1].set_title("Heatmap Overlay", fontsize=13)
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(compare_path, dpi=150, bbox_inches="tight")
    plt.close()

    return overlay_path


def batch_process(input_dir, output_dir):
    """
    批量处理目录下所有图片，并额外生成汇总对比图（上下两行：原图 + 叠加）。
    """
    os.makedirs(output_dir, exist_ok=True)

    # 收集所有图片
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp")
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(input_dir, ext)))
        image_paths.extend(glob.glob(os.path.join(input_dir, ext.upper())))
    image_paths = sorted(set(image_paths))

    if not image_paths:
        print(f"[错误] 在 {input_dir} 中未找到任何图片文件！")
        return

    print(f"找到 {len(image_paths)} 张图片，开始处理...\n")

    # 逐张处理并保存
    results = []
    for i, path in enumerate(image_paths):
        try:
            img_rgb, heatmap, overlay = generate_heatmap(path)
            save_single(path, output_dir)
            results.append((img_rgb, overlay, os.path.basename(path)))
            print(f"  [{i+1}/{len(image_paths)}] ✓ {os.path.basename(path)}")
        except Exception as e:
            print(f"  [{i+1}/{len(image_paths)}] ✗ {os.path.basename(path)} - {e}")

    if not results:
        print("没有成功处理的图片。")
        return

    # --- 生成汇总对比大图（每 8 张一批）---
    # max_cols = 8
    # for batch_start in range(0, len(results), max_cols):
    #     batch = results[batch_start:batch_start + max_cols]
    #     n = len(batch)
    #
    #     fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))
    #     if n == 1:
    #         axes = axes.reshape(2, 1)
    #
    #     for j, (orig, over, name) in enumerate(batch):
    #         axes[0, j].imshow(orig)
    #         axes[0, j].axis("off")
    #         axes[1, j].imshow(over)
    #         axes[1, j].axis("off")
    #
    #     plt.subplots_adjust(wspace=0.02, hspace=0.02)
    #     batch_idx = batch_start // max_cols + 1
    #     summary_path = os.path.join(output_dir, f"summary_batch{batch_idx}.png")
    #     plt.savefig(summary_path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    #     plt.close()
    #     print(f"\n汇总对比图已保存: {summary_path}")

    print(f"\n全部完成！共处理 {len(results)} 张图片")
    print(f"输出目录: {output_dir}")
    print(f"\n每张图片生成3个文件:")
    print(f"  *_overlay.jpg  - 热力图叠加到原图")
    print(f"  *_heatmap.jpg  - 纯热力图")
    print(f"  *_compare.jpg  - 原图与叠加图对比")


# ============================================================
if __name__ == "__main__":
    batch_process(INPUT_DIR, OUTPUT_DIR)