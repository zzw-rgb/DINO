import argparse
import os
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision.datasets import ImageFolder

import config
from model import DINO
from utils import run_utils


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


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


def load_stage2_model(args, num_class, device):
    """构建 DINO 分类模型，并加载第二阶段训练好的权重。"""
    pre_model = run_utils.resolve_model_path(args.pre_model, "stage2")
    if not os.path.exists(pre_model):
        raise FileNotFoundError(f"cannot find stage2 weights: {pre_model}. Please run trainstage2.py first.")

    model = DINO.DINOClassifier(
        num_class=num_class,
        backbone_name=args.backbone,
        image_size=args.image_size,
        pretrained=False,
        dropout=0.0,
        freeze_encoder=False,
    ).to(device)
    incompatible = model.load_state_dict(load_stage2_state(pre_model), strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"stage2 weights do not match: "
            f"missing={len(incompatible.missing_keys)}, unexpected={len(incompatible.unexpected_keys)}"
        )
    model.eval()
    print(f"model: {pre_model}")
    return model


def predict_image(model, device, image_path, index2class, transform):
    """读取一张图片，完成预处理、模型预测，并把预测类别写到原图上。"""
    ori_img = cv2.imread(str(image_path), 1)
    if ori_img is None:
        raise ValueError(f"OpenCV failed to read image: {image_path}")

    # OpenCV 读入的是 BGR；PIL/torchvision transform 按 RGB 处理。
    rgb_img = cv2.cvtColor(ori_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_img)
    img = transform(pil_img).unsqueeze(dim=0).to(device)

    with torch.no_grad():
        pred = model(img)
        prediction = torch.argsort(pred, dim=-1, descending=True)

    label = index2class[prediction[:, 0].item()]
    cv2.putText(ori_img, "this is " + label, (30, 30), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 1)
    return label, ori_img


def collect_image_paths(input_path, mode, recursive):
    """根据输入路径和模式，收集需要推理的图片文件。"""
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"cannot find input path: {input_path}")

    if mode == "auto":
        mode = "folder" if input_path.is_dir() else "image"

    if mode == "image":
        if not input_path.is_file():
            raise ValueError(f"--mode image needs a file path: {input_path}")
        return [input_path]

    if not input_path.is_dir():
        raise ValueError(f"--mode folder needs a folder path: {input_path}")

    pattern = "**/*" if recursive else "*"
    image_paths = [
        path for path in input_path.glob(pattern)
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    image_paths.sort()
    if not image_paths:
        raise FileNotFoundError(f"no images found in folder: {input_path}")
    return image_paths


def unique_path(path):
    """如果目标文件已存在，自动追加编号，避免覆盖之前的预测结果。"""
    path = Path(path)
    if not path.exists():
        return path

    index = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
        index += 1


def save_result(result_img, image_path, input_path, save_dir):
    """保存带预测文字的图片；文件夹推理时保留相对目录结构。"""
    save_dir = Path(save_dir)
    input_path = Path(input_path)

    if input_path.is_dir():
        relative_path = image_path.resolve().relative_to(input_path.resolve())
    else:
        relative_path = image_path.name

    save_path = unique_path(save_dir / relative_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), result_img)
    return save_path


def main(args):
    # 兼容旧参数 --img_path；新代码推荐使用 --input_path。
    input_path = args.input_path or args.img_path
    if input_path is None:
        raise ValueError("please set --input_path or --img_path.")

    # 类别顺序必须和训练分类头时一致，这里从 train 目录读取 ImageFolder 的类别顺序。
    class_dataset = ImageFolder(root=config.train_data_path)
    index2class = class_dataset.classes

    device = get_device()
    model = load_stage2_model(args, len(index2class), device)
    image_paths = collect_image_paths(input_path, args.mode, args.recursive)
    transform = config.build_test_transform(args.image_size)

    for image_path in image_paths:
        label, result_img = predict_image(model, device, image_path, index2class, transform)
        message = f"{image_path}: {label}"

        if args.save_dir:
            save_path = save_result(result_img, image_path, input_path, args.save_dir)
            message += f" | saved: {save_path}"

        print(message)

        if not args.no_show:
            cv2.imshow("prediction", result_img)
            key = cv2.waitKey(0)
            if key in (27, ord("q"), ord("Q")):
                break

    if not args.no_show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DINO image prediction")
    parser.add_argument("--pre_model", default=config.stage2_model, type=str, help="stage2 weights path or auto:stage2")
    parser.add_argument("--input_path", default=None, type=str, help="image or folder path")
    parser.add_argument("--img_path", default="img_path", type=str, help="compatible alias for input path")
    parser.add_argument("--mode", default="auto", choices=["auto", "image", "folder"], help="prediction mode")
    parser.add_argument("--recursive", action="store_true", help="scan folders recursively")
    parser.add_argument("--save_dir", default=None, type=str, help="optional output folder for labeled images")
    parser.add_argument("--no_show", action="store_true", help="do not open OpenCV windows")
    parser.add_argument("--backbone", default=config.backbone_name, type=str, help="timm backbone name")
    parser.add_argument("--image_size", default=config.image_size, type=int, help="input image size")

    args = parser.parse_args()
    main(args)
