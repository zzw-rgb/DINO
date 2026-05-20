import os

from torchvision import transforms
from torchvision.transforms import InterpolationMode


# 是否优先使用 GPU；如果本机没有 CUDA，训练脚本会自动退回 CPU。
use_gpu = True

# 默认使用第 0 张显卡；命令行 --device 会覆盖这里的设置。
gpu_name = 0

# DINO 使用 timm 创建 backbone；默认选择较轻的 ViT-Tiny，方便在普通显卡上实验。
backbone_name = "vit_tiny_patch16_224"

# timm 的 ImageNet 预训练模型通常使用 224 输入；显存紧张时可以在命令行改小。
image_size = 224

# 每张图片生成 2 个 global view + local_crops_number 个 local view。
local_crops_number = 2

# DINO head 输出维度。原论文常用 65536，小数据集/小显存下 8192 更轻。
dino_out_dim = 8192

# 为兼容旧脚本保留 patch_size；现在 patch 大小由 timm backbone 名称决定。
patch_size = 16

# 本项目按 ImageFolder 格式组织数据：dataset/train/类别名、dataset/test/类别名。
train_data_path = os.path.join("dataset", "train")
test_data_path = os.path.join("dataset", "test")

# runs 保存每次训练的完整输出；weights 同步保存最新/最优权重，方便直接使用。
save_path = "weights"
run_path = "runs"

# auto 表示自动从 runs/stage*/ 中寻找最新一次训练的权重。
stage1_model = "auto:stage1"
stage2_model = "auto:stage2"
pre_model = stage2_model

# 这些权重名字会在每次训练时更新，同时每个 run 的副本也会归档到 weights/stage*/。
stage1_best_model = os.path.join(save_path, "model_stage1_best.pth")
stage2_best_model = os.path.join(save_path, "model_stage2_best.pth")
stage1_latest_model = os.path.join(save_path, "model_stage1_latest.pth")
stage2_latest_model = os.path.join(save_path, "model_stage2_latest.pth")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_train_transform(size=image_size):
    """第二阶段分类训练的数据增强；第一阶段 DINO 会使用专门的多视图增强。"""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(size, scale=(0.6, 1.0), interpolation=InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_test_transform(size=image_size):
    """测试和推理阶段使用确定性预处理，保证每次评估结果可复现。"""
    return transforms.Compose(
        [
            transforms.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


# 保留这几个变量，方便旧代码或交互式调试直接使用。
train_transform = build_train_transform()
test_transform = build_test_transform()
main_transform = test_transform
