import torch
import math


class GaussianOcclusion:
    """
    正态分布方块遮挡：随机放置小方块，方块中心位置按二维高斯分布采样，
    中心区域方块密集、边缘稀疏，保证全局覆盖。
    """

    def __init__(self, sigma_ratio=0.33, num_patches=30, patch_size=0.12, color='mean'):
        """
        Args:
            sigma_ratio: 高斯标准差占图像边长的比例，控制方块集中程度
            num_patches: 方块数量
            patch_size:  方块边长占图像边长的比例
            color:       'mean' 使用图像均值填充, 'gray' 使用零值, 或具体 RGB 值
        """
        self.sigma_ratio = sigma_ratio
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.color = color

    def __call__(self, img):
        if img.dim() == 3:
            return self._occlude_single(img)
        elif img.dim() == 4:
            return torch.stack([self._occlude_single(x) for x in img])
        else:
            raise ValueError(f"Expected 3D or 4D tensor, got {img.dim()}D")

    def _occlude_single(self, img):
        img = img.clone()
        C, H, W = img.shape

        # 确定填充颜色
        if self.color == 'mean':
            fill_color = img.mean(dim=[1, 2], keepdim=True)  # [C, 1, 1]
        elif self.color == 'gray':
            fill_color = torch.zeros(C, 1, 1, device=img.device, dtype=img.dtype)
        else:
            fill_color = torch.tensor(self.color, device=img.device, dtype=img.dtype).view(C, 1, 1)

        # 方块尺寸
        ph = int(H * self.patch_size)
        pw = int(W * self.patch_size)

        # 方块中心按高斯分布采样
        sigma_h = H * self.sigma_ratio
        sigma_w = W * self.sigma_ratio
        cy, cx = H / 2.0, W / 2.0

        centers_y = torch.randn(self.num_patches) * sigma_h + cy
        centers_x = torch.randn(self.num_patches) * sigma_w + cx

        for i in range(self.num_patches):
            y_c = int(centers_y[i].item())
            x_c = int(centers_x[i].item())

            y0 = max(0, y_c - ph // 2)
            y1 = min(H, y_c + ph // 2)
            x0 = max(0, x_c - pw // 2)
            x1 = min(W, x_c + pw // 2)

            if y0 >= y1 or x0 >= x1:
                continue

            img[:, y0:y1, x0:x1] = fill_color

        return img


class CenterShuffleOcclusion:
    """打乱中心区域像素，破坏结构但保持统计特性"""

    def __init__(self, occlusion_ratio=0.5, block_size=4):
        self.occlusion_ratio = occlusion_ratio
        self.block_size = block_size

    def __call__(self, img):
        # 处理 batch 维度
        if img.dim() == 3:
            return self._process_single(img)
        elif img.dim() == 4:
            return torch.stack([self._process_single(x) for x in img])
        else:
            raise ValueError(f"Expected 3D or 4D tensor, got {img.dim()}D")

    def _process_single(self, img):
        """处理单张图像 [C, H, W]"""
        img = img.clone()
        C, H, W = img.shape

        block_h = int(H * self.occlusion_ratio)
        block_w = int(W * self.occlusion_ratio)
        top = (H - block_h) // 2
        left = (W - block_w) // 2

        # 提取中心并打乱
        center = img[:, top:top + block_h, left:left + block_w]
        shuffled = self._shuffle_blocks(center)
        img[:, top:top + block_h, left:left + block_w] = shuffled

        return img

    def _shuffle_blocks(self, x):
        C, H, W = x.shape
        bs = self.block_size

        nh, nw = H // bs, W // bs
        if nh == 0 or nw == 0:
            return x  # 区域太小，无法打乱

        x_crop = x[:, :nh * bs, :nw * bs]

        # reshape 成块
        x_blocks = x_crop.view(C, nh, bs, nw, bs)
        x_blocks = x_blocks.permute(0, 1, 3, 2, 4).contiguous()
        x_blocks = x_blocks.view(C, nh * nw, bs * bs)

        # 打乱块的顺序
        perm = torch.randperm(nh * nw, device=x.device)
        x_blocks = x_blocks[:, perm, :]

        # 还原
        x_blocks = x_blocks.view(C, nh, nw, bs, bs)
        x_blocks = x_blocks.permute(0, 1, 3, 2, 4).contiguous()
        shuffled = x_blocks.view(C, nh * bs, nw * bs)

        # 复制回原始大小（处理边缘）
        result = x.clone()
        result[:, :nh * bs, :nw * bs] = shuffled

        return result


class CenterOcclusion:
    """
    中心区域遮挡
    遮挡图像中心的判别性内容，保留边缘背景
    """

    def __init__(self,
                 occlusion_ratio=0.5,  # 遮挡区域占图像的比例（边长比例）
                 color='mean'):  # 'mean', 'gray', 或具体RGB值
        self.occlusion_ratio = occlusion_ratio
        self.color = color

    def __call__(self, img):
        """
        Args:
            img: [C, H, W] 或 [B, C, H, W] tensor
        """
        if img.dim() == 3:
            return self._occlude_single(img)
        elif img.dim() == 4:
            return torch.stack([self._occlude_single(x) for x in img])

    def _occlude_single(self, img):
        img = img.clone()
        C, H, W = img.shape

        # 计算中心遮挡区域的大小
        block_h = int(H * self.occlusion_ratio)
        block_w = int(W * self.occlusion_ratio)

        # 计算中心位置
        top = (H - block_h) // 2
        left = (W - block_w) // 2

        # 确定遮挡颜色
        if self.color == 'mean':
            fill_color = img.mean(dim=[1, 2], keepdim=True)  # [C, 1, 1]
        elif self.color == 'gray':
            fill_color = torch.zeros(C, 1, 1, device=img.device)
        else:
            fill_color = torch.tensor(self.color, device=img.device).view(C, 1, 1)

        # 遮挡中心区域
        img[:, top:top + block_h, left:left + block_w] = fill_color

        return img