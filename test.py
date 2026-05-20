import argparse
import os

import torch
from torchvision.datasets import ImageFolder

import config
from model import DINO
from utils import run_utils


def get_device():
    """优先使用配置中的 GPU；没有 CUDA 时自动回退到 CPU。"""
    if torch.cuda.is_available() and config.use_gpu:
        device = torch.device("cuda:" + str(config.gpu_name))
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")
    return device


def load_stage2_state(path):
    """兼容新 checkpoint dict 和旧的纯 state_dict 保存格式。"""
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        return checkpoint["model"]
    return checkpoint


def test(args):
    device = get_device()

    test_dataset = ImageFolder(
        root=config.test_data_path,
        transform=config.build_test_transform(args.image_size),
    )
    test_data = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = DINO.DINOClassifier(
        num_class=len(test_dataset.classes),
        backbone_name=args.backbone,
        image_size=args.image_size,
        pretrained=False,
        dropout=0.0,
        freeze_encoder=False,
    ).to(device)

    args.pre_model = run_utils.resolve_model_path(args.pre_model, "stage2")
    if not os.path.exists(args.pre_model):
        raise FileNotFoundError(f"cannot find stage2 weights: {args.pre_model}. Please run trainstage2.py first.")
    incompatible = model.load_state_dict(load_stage2_state(args.pre_model), strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"stage2 weights do not match: "
            f"missing={len(incompatible.missing_keys)}, unexpected={len(incompatible.unexpected_keys)}"
        )

    total_correct_1, total_correct_5, total_num = 0.0, 0.0, 0.0
    topk = min(5, len(test_dataset.classes))

    model.eval()
    with torch.no_grad():
        for data, target in test_data:
            data, target = data.to(device), target.to(device)
            pred = model(data)

            total_num += data.size(0)
            prediction = torch.argsort(pred, dim=-1, descending=True)
            top1_acc = torch.sum((prediction[:, 0:1] == target.unsqueeze(dim=-1)).any(dim=-1).float()).item()
            top5_acc = torch.sum((prediction[:, 0:topk] == target.unsqueeze(dim=-1)).any(dim=-1).float()).item()
            total_correct_1 += top1_acc
            total_correct_5 += top5_acc

        top1 = total_correct_1 / total_num * 100
        top5 = total_correct_5 / total_num * 100
        print(f"test | model={args.pre_model} | samples={int(total_num)} | top1={top1:.3f}% | top5={top5:.3f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test DINO classifier")
    parser.add_argument("--batch_size", default=32, type=int, help="batch size")
    parser.add_argument("--pre_model", default=config.stage2_model, type=str, help="stage2 weights path or auto:stage2")
    parser.add_argument("--num_workers", default=0, type=int, help="data loader workers")
    parser.add_argument("--backbone", default=config.backbone_name, type=str, help="timm backbone name")
    parser.add_argument("--image_size", default=config.image_size, type=int, help="input image size")

    args = parser.parse_args()
    test(args)
