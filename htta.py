import os
import clip
import torch
import argparse
import yaml
from tqdm import tqdm
import logging
from datetime import datetime
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from dataset.general import load_test
from dataset.augmentation import GaussianOcclusion, CenterOcclusion, CenterShuffleOcclusion
import torchvision.utils as vutils
from PIL import Image
from methods.utils_diffusion import get_sd_model, get_scheduler_config
from weight_calculator import get_diffusion_weights_standard

__classification__ = ["dtd", "caltech101", "eurosat", "ucf101", "flower102", "pets", "aircraft", "food101", "SUN397",
                      "cars", "imagenet", "imagenet-a", "imagenet-r", "imagenet-sketch", "imagenet-v2"]

# ========== 参数解析 ==========
parser = argparse.ArgumentParser()
parser.add_argument("--task_name", default="dtd", type=str)
parser.add_argument("--weight_type", default="tif", type=str)
parser.add_argument("--sd_version", default="2-1", type=str)
parser.add_argument("--config", default="/home/yfj/htta/configs/htta_config.yaml", type=str)
parser.add_argument("--gpu", default="1", type=str, help="指定GPU设备")  # 新增
args = parser.parse_args()

# ========== 指定 GPU ==========
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

# ========== 加载配置 ==========
with open(args.config, 'r') as f:
    cfg = yaml.load(f, Loader=yaml.FullLoader)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using GPU: {args.gpu}, Device: {device}")

# 命令行参数覆盖配置文件（只有指定时才覆盖）
if args.weight_type is not None:
    cfg["weight_type"] = args.weight_type
if args.sd_version is not None:
    cfg["sd_version"] = args.sd_version

# 加载任务特定配置
if args.task_name in cfg:
    for k, v in cfg[args.task_name].items():
        cfg[k] = v

# 创建日志目录
os.makedirs('log', exist_ok=True)
current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file_path = f'log/{args.task_name}_{current_time}.txt'
logging.basicConfig(filename=log_file_path, level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ========== 设备配置 ==========
print(f"Using device: {device}")
print(f"Task: {args.task_name}")
print(f"Weight type: {cfg['weight_type']}")
print(f"SD version: {cfg['sd_version']}")
print(f"Data dir: {cfg['data_dir']}")
print(f"Backbone: {cfg['backbone']}")

# ========== 数据集映射 ==========
dataset_mapping = {
    'eurosat': 'eurosat_Gen', 'caltech101': 'caltech101_Gen', 'dtd': 'dtd_Gen',
    'ucf101': 'ucf101_Gen', 'flower102': 'flower102_Gen', 'pets': 'pets_Gen',
    'food101': 'food101_Gen', 'aircraft': 'aircraft_Gen', 'SUN397': 'SUN397_Gen',
    'cars': 'cars_Gen', 'imagenet': 'imagenet_Gen', 'imagenet-a': 'imagenet-a_Gen',
    'imagenet-r': 'imagenet-r_Gen', 'imagenet-sketch': 'imagenet-sketch_Gen',
    'imagenet-v2': 'imagenet-v2_Gen'
}

if args.task_name in __classification__:

    # ========== 加载扩散模型 (TIF 需要 VAE) ==========
    vae = None

    # ========== 构建参数字典供 get_sd_model 和 get_scheduler_config 使用 ==========
    sd_args = {
        "version": cfg["sd_version"],
        "dtype": cfg.get("dtype", "float16"),
        "log_root": cfg.get("log_root", "./model"),
        "local_model_path": cfg.get("local_model_path", None)
    }

    scheduler_config = get_scheduler_config(sd_args)

    # ========== TIF 权重需要加载扩散模型 ==========
    if cfg["weight_type"] == 'tif':
        print(f"Loading Stable Diffusion {cfg['sd_version']} for TIF weights...")

        vae, tokenizer, text_encoder, unet, scheduler, pipe= get_sd_model(sd_args)
        vae = vae.to(device).half()

        # 根据配置选择精度
        if cfg.get("dtype", "float16") == "float16":
            vae = vae.half()

        # VAE 需要的预处理 效果不好检查这里可能是像素尺寸问题
        vae_transform = transforms.Compose([
            transforms.Resize(512, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(512),
            transforms.Lambda(lambda img: img.convert("RGB")),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

        gpu_augmentation = GaussianOcclusion(
            sigma_ratio=cfg.get("sigma_ratio", 0.33),
            color='mean'
        )

        # gpu_augmentation = CenterShuffleOcclusion(
        #     occlusion_ratio=cfg.get("occlusion_ratio", 0.8),
        #     block_size = 4
        # )

        # ========== 加载数据 ==========
        dataset_dir = dataset_mapping.get(args.task_name, args.task_name)
        _, vae_loader = load_test(
            batch_size=cfg.get("batch_size", 1),
            preprocess=vae_transform,
            root=cfg["data_dir"],
            dataset_dir=dataset_dir
        )

        # ========== 收集所有图像并生成增强版本 ==========
        all_weights = []
        all_labels = []
        sample_idx = 0

        print("Loading and augmenting images...")

        with torch.no_grad():
            for batch in tqdm(vae_loader, desc="Processing images"):
                if isinstance(batch, dict):
                    imgs = batch["image"]
                    labels = batch["label"]
                else:
                    imgs, labels = batch

                imgs = imgs.to(device)

                # 批量增强（一次处理整个批次）
                imgs_aug = gpu_augmentation(imgs)

                # ========== 保存原图和增强图 ==========
                os.makedirs('output_images', exist_ok=True)

                for i in range(imgs.shape[0]):
                    label = labels[i].item() if torch.is_tensor(labels[i]) else labels[i]

                    # 反归一化：从 [-1, 1] 转回 [0, 1]
                    img_orig = (imgs[i].cpu() + 1) / 2
                    img_aug = (imgs_aug[i].cpu() + 1) / 2

                    # # 方式1：分别保存
                    # vutils.save_image(img_orig, f'output_images/sample_{sample_idx}_label{label}_original.png')
                    # vutils.save_image(img_aug, f'output_images/sample_{sample_idx}_label{label}_augmented.png')

                    # 方式2：并排对比保存
                    comparison = torch.cat([img_orig, img_aug], dim=2)  # 水平拼接
                    vutils.save_image(comparison, f'output_images/sample_{sample_idx}_label{label}_comparison.png')

                    print(f"Saved images for sample {sample_idx}")
                    sample_idx += 1

                # 批量计算权重
                batch_weights = get_diffusion_weights_standard(
                    sd_args,
                    weight_type='tif',
                    vae=vae,
                    images=imgs,
                    images_aug=imgs_aug,
                    device=device,
                    T=1000,
                    delta_offset=1.0
                )

                # 记录结果
                for i in range(imgs.shape[0]):
                    label = labels[i].item() if torch.is_tensor(labels[i]) else labels[i]
                    all_weights.append(batch_weights[i].cpu())
                    all_labels.append(label)

                    print(f"Sample {sample_idx}: label={label}, weight_mean={batch_weights[i].mean().item():.6f}")
                    # sample_idx += 1

                del imgs, imgs_aug, batch_weights
                torch.cuda.empty_cache()

                # ========== 只跑一个 batch 就停止 ==========
                break

        # ========== 保存完整权重 ==========
        all_weights_tensor = torch.stack(all_weights, dim=0)  # [N, T]
        print(f"\nTotal samples: {len(all_weights)}")
        print(f"Weights tensor shape: {all_weights_tensor.shape}")  # 应该是 [N, 1000]

        # 保存到文件
        save_path = f'weights/{args.task_name}_tif_weights.pt'
        os.makedirs('weights', exist_ok=True)
        torch.save({
            'weights': all_weights_tensor,  # [N, T]
            'labels': all_labels,
            'T': 1000,
            'delta_offset': 1.0
        }, save_path)
        print(f"Weights saved to {save_path}")

        # with torch.no_grad():
        #     for batch in tqdm(vae_loader, desc="Processing images"):
        #         batch_data = batch
        #         if isinstance(batch_data, dict):
        #             imgs = batch_data["image"]
        #             labels = batch_data["label"]
        #         else:
        #             imgs, labels = batch_data
        #
        #         imgs = imgs.to(device)
        #         # images_list.append(imgs)
        #
        #         # 修复：使用实际的批次大小，避免最后一个批次索引越界
        #         current_batch_size = imgs.shape[0]

                # # ========== 逐样本处理 ==========
                # for i in range(current_batch_size):
                #     # 获取单个样本 [1, C, H, W]
                #     img = imgs[i:i + 1]
                #     label = labels[i].item() if torch.is_tensor(labels[i]) else labels[i]
                #
                #     # 生成增强样本
                #     imgs_aug = gpu_augmentation(img)
                #
                #     # # 计算单个样本的权重
                #     # weight = compute_single_sample_weight(
                #     #     vae=vae,
                #     #     image=img,
                #     #     image_aug=img_aug,
                #     #     device=device,
                #     #     T=T,
                #     #     delta_offset=cfg.get("delta_offset", 1.0)
                #     # )
                #
                #     # 批量计算权重 [B, T]
                #     batch_weights = get_diffusion_weights(
                #         weight_type='tif',
                #         vae=vae,
                #         images=imgs,
                #         images_aug=imgs_aug,
                #         device=device,
                #         T=T,
                #         delta_offset=delta_offset
                #     )
                #
                #     # 保存结果
                #     for i in range(imgs.shape[0]):
                #         label = labels[i].item() if torch.is_tensor(labels[i]) else labels[i]
                #         all_weights.append(batch_weights[i])
                #         all_labels.append(label)
                #
                #         print(f"Sample {sample_idx}: label={label}, weight_mean={batch_weights[i].mean().item():.6f}")
                #         logging.info(
                #             f"Sample {sample_idx}: label={label}, weight_mean={batch_weights[i].mean().item():.6f}")
                #         sample_idx += 1
                #
                #     del imgs, imgs_aug
                #     torch.cuda.empty_cache()


                #     # 保存权重和标签
                #     all_weights.append(weight.cpu())
                #     all_labels.append(label)
                #
                #     # 输出当前样本的权重
                #     print(f"Sample {sample_idx}: label={label}, weight={weight.item():.6f}")
                #     logging.info(f"Sample {sample_idx}: label={label}, weight={weight.item():.6f}")
                #
                #     sample_idx += 1
                #
                # # 清理显存
                # del imgs
                # torch.cuda.empty_cache()

    # # 加载 CLIP 模型
    # clip_model, preprocess = clip.load(cfg["backbone"], device=device)
    # clip_model.eval()
    #
    # # 根据数据集加载测试数据
    # dataset_mapping = {
    #     'eurosat': 'eurosat_Gen',
    #     'caltech101': 'caltech101_Gen',
    #     'dtd': 'dtd_Gen',
    #     'ucf101': 'ucf101_Gen',
    #     'flower102': 'flower102_Gen',
    #     'pets': 'pets_Gen',
    #     'food101': 'food101_Gen',
    #     'aircraft': 'aircraft_Gen',
    #     'SUN397': 'SUN397_Gen',
    #     'cars': 'cars_Gen',
    #     'imagenet': 'imagenet_Gen',
    #     'imagenet-a': 'imagenet-a_Gen',
    #     'imagenet-r': 'imagenet-r_Gen',
    #     'imagenet-sketch': 'imagenet-sketch_Gen',
    #     'imagenet-v2': 'imagenet-v2_Gen'
    # }
    #
    # dataset_dir = dataset_mapping.get(args.task_name)
    # test_data, test_loader = load_test(
    #     batch_size=cfg["batch_size"],
    #     preprocess=preprocess,
    #     root=cfg["data_dir"],
    #     dataset_dir=dataset_dir
    # )
    # classes = test_data.classes
    # n_cls = len(classes)
    #
    # logging.info('Dataset: %s', args.task_name)
    # logging.info('Number of classes: %d', n_cls)
    # logging.info('Number of batches: %d', len(test_loader))
    # print(f"Dataset: {args.task_name}")
    # print(f"Number of classes: {n_cls}")
    # print(f"Number of batches: {len(test_loader)}")
    #
    # # 构建文本特征（零样本分类）
    # prompt_template = "a photo of a {}"
    # text_prompts = [prompt_template.format(cls) for cls in classes]
    # text_tokens = clip.tokenize(text_prompts).to(device)
    #
    # with torch.no_grad():
    #     text_features = clip_model.encode_text(text_tokens)
    #     text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    #
    # # 测试循环
    # correct = 0
    # total = 0
    # class_correct = {cls: 0 for cls in classes}
    # class_total = {cls: 0 for cls in classes}
    #
    # for batch in tqdm(test_loader, desc="Testing"):
    #     images, labels = batch[0].to(device), batch[1]
    #
    #     with torch.no_grad():
    #         # 计算图像特征
    #         image_features = clip_model.encode_image(images)
    #         image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    #
    #         # 计算相似度并预测
    #         similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
    #         predictions = similarity.argmax(dim=-1).cpu()
    #
    #     # 统计准确率
    #     correct += (predictions == labels).sum().item()
    #     total += labels.size(0)
    #
    #     # 按类别统计
    #     for pred, label in zip(predictions, labels):
    #         cls_name = classes[label.item()]
    #         class_total[cls_name] += 1
    #         if pred.item() == label.item():
    #             class_correct[cls_name] += 1
    #
    # # 计算最终准确率
    # accuracy = correct / total
    #
    # print("\n" + "=" * 50)
    # print(f"Overall Accuracy: {accuracy * 100:.2f}%")
    # print("=" * 50)
    # logging.info("Overall Accuracy: %.4f", accuracy)
    #
    # # 输出每类准确率
    # print("\nPer-class Accuracy:")
    # print("-" * 50)
    # for cls in classes:
    #     if class_total[cls] > 0:
    #         cls_acc = class_correct[cls] / class_total[cls]
    #         print(f"  {cls}: {cls_acc * 100:.2f}% ({class_correct[cls]}/{class_total[cls]})")
    #         logging.info("%s: %.4f", cls, cls_acc)