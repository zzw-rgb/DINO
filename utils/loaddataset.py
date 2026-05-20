from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.transforms import InterpolationMode


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _blur_kernel(image_size):
    """根据输入尺寸生成一个奇数高斯核，避免小图上 kernel 过大。"""
    kernel = max(3, int(image_size * 0.1))
    if kernel % 2 == 0:
        kernel += 1
    return kernel


class DINOAugmentation:
    """DINO 多视图增强。

    一张图片会被增强成 2 个 global view 和若干 local view。
    本项目为了兼容普通 timm ViT，所有 view 最终 resize 到同一个 image_size。
    """

    def __init__(
        self,
        image_size=224,
        local_crops_number=2,
        global_scale=(0.4, 1.0),
        local_scale=(0.05, 0.4),
        mean=None,
        std=None,
    ):
        mean = mean or IMAGENET_MEAN
        std = std or IMAGENET_STD
        blur_kernel = _blur_kernel(image_size)

        normalize = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

        # 第一张 global view 使用更强的模糊，是 DINO 论文里的常见配置。
        self.global_transform1 = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    image_size,
                    scale=global_scale,
                    interpolation=InterpolationMode.BICUBIC,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                transforms.GaussianBlur(kernel_size=blur_kernel, sigma=(0.1, 2.0)),
                normalize,
            ]
        )

        # 第二张 global view 加入 solarize，让两个 teacher 视图保留差异。
        self.global_transform2 = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    image_size,
                    scale=global_scale,
                    interpolation=InterpolationMode.BICUBIC,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=blur_kernel, sigma=(0.1, 2.0))],
                    p=0.1,
                ),
                transforms.RandomSolarize(threshold=128, p=0.2),
                normalize,
            ]
        )

        # local view 裁剪比例更小，只给 student 使用，帮助模型学习局部到整体的一致性。
        self.local_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    image_size,
                    scale=local_scale,
                    interpolation=InterpolationMode.BICUBIC,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=blur_kernel, sigma=(0.1, 2.0))],
                    p=0.5,
                ),
                normalize,
            ]
        )
        self.local_crops_number = local_crops_number

    def __call__(self, image):
        crops = [self.global_transform1(image), self.global_transform2(image)]
        crops.extend(self.local_transform(image) for _ in range(self.local_crops_number))
        return crops


class PreDataset(ImageFolder):
    """第一阶段 DINO 自监督预训练数据集。

    标签不会参与 DINO loss，只保留下来方便调试和保持 ImageFolder 的数据组织方式。
    """

    def __getitem__(self, item):
        path, target = self.samples[item]
        img = self.loader(path)

        # transform 会返回多张增强视图，DataLoader 会自动把同一视图堆成 batch。
        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target
