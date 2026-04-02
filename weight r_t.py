import torch
import matplotlib.pyplot as plt

# 读取权重文件
data = torch.load('weights/food101_tif_weights.pt')
weights = data['weights']
labels = data['labels']

# 用变量控制，方便修改
sample_idx = 0

# 取出某个样本的权重
sample_weights = weights[sample_idx]

# 打印一些关键信息，方便排查
print(f"weights dtype: {weights.dtype}")
print(f"weights device: {weights.device}")
print(f"weights shape: {weights.shape}")
print(f"sample_weights device: {sample_weights.device}")
print(f"sample_weights shape: {sample_weights.shape}")
print(f"Sample {sample_idx} weights (raw tensor): {sample_weights}")

# ✅ 确保转到 CPU 并转 numpy，必要时 squeeze 成 1D
sample_weights_np = sample_weights.detach().cpu().squeeze().numpy()

# 画图
plt.figure(figsize=(12, 4))
plt.plot(sample_weights_np)
plt.xlabel('Timestep t')
plt.ylabel('Weight r_t')
plt.title(f'TIF Weights across timesteps for Sample {sample_idx}')
plt.tight_layout()
plt.savefig(f'sample_{sample_idx}_weights.png', dpi=200)
plt.close()

print(f"图像已保存为 sample_{sample_idx}_weights.png")
