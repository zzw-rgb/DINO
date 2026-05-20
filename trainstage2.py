import argparse
import os

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

import config
from model import DINO
from utils import run_utils


def get_device(args):
    """优先使用命令行指定的 GPU；没有 CUDA 时自动回退到 CPU。"""
    return run_utils.get_device(args.device)


def evaluate(model, eval_data, device, num_classes):
    """在验证/测试集上计算 top1 和 top5 准确率。"""
    model.eval()
    total_correct_1, total_correct_5, total_num = 0.0, 0.0, 0
    topk = min(5, num_classes)

    with torch.no_grad():
        for data, target in eval_data:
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
    return top1, top5


def load_stage1_backbone(model, weight_path):
    """加载第一阶段保存的 student backbone。"""
    checkpoint = torch.load(weight_path, map_location="cpu")
    student_state = checkpoint["student"]
    backbone_state = {
        key.replace("backbone.", "", 1): value
        for key, value in student_state.items()
        if key.startswith("backbone.")
    }
    return model.backbone.load_state_dict(backbone_state, strict=False)


def maybe_load_stage1(model, args):
    """默认加载最新 stage1 DINO 权重；传 --pre_model none 可以跳过。"""
    if str(args.pre_model).lower() in {"", "none", "false"}:
        return "none"

    args.pre_model = run_utils.resolve_model_path(args.pre_model, "stage1")
    if not os.path.exists(args.pre_model):
        raise FileNotFoundError(f"cannot find stage1 weights: {args.pre_model}. Please run trainstage1.py first.")

    incompatible = load_stage1_backbone(model, args.pre_model)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"stage1 weights do not match: "
            f"missing={len(incompatible.missing_keys)}, unexpected={len(incompatible.unexpected_keys)}"
        )
    return args.pre_model


def train(args):
    device = get_device(args)

    train_dataset = ImageFolder(
        root=config.train_data_path,
        transform=config.build_train_transform(args.image_size),
    )
    train_data = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    eval_dataset = ImageFolder(
        root=config.test_data_path,
        transform=config.build_test_transform(args.image_size),
    )
    eval_data = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    if len(train_data) == 0:
        raise ValueError("training set is empty, please check dataset/train.")
    if len(eval_data) == 0:
        raise ValueError("test set is empty, please check dataset/test.")

    # 默认冻结 DINO encoder，只训练线性分类头；加 --train_encoder 后做全模型微调。
    model = DINO.DINOClassifier(
        num_class=len(train_dataset.classes),
        backbone_name=args.backbone,
        image_size=args.image_size,
        pretrained=args.pretrained,
        dropout=args.dropout,
        freeze_encoder=not args.train_encoder,
    ).to(device)
    loaded_stage1 = maybe_load_stage1(model, args)

    loss_criterion = torch.nn.CrossEntropyLoss()
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    run_dir = run_utils.create_run_dir("stage2")
    print(f"stage2 | device={device} | samples={len(train_dataset)} | batches={len(train_data)} | stage1={loaded_stage1}")
    print(f"run_dir: {run_dir}")
    run_utils.save_model_structure(
        run_dir,
        model,
        args=args,
        extra={
            "classes": train_dataset.classes,
            "best_metric": "max_top1_acc",
            "method": "DINO linear evaluation" if not args.train_encoder else "DINO fine tuning",
        },
    )

    losses = []
    top1_values = []
    top5_values = []
    best_top1 = -1.0
    best_loss = float("inf")
    best_model_path = run_dir / "model_stage2_best.pth"
    latest_model_path = run_dir / "model_stage2_latest.pth"

    for epoch in range(1, args.max_epoch + 1):
        model.train()
        total_loss = 0.0
        for data, target in train_data:
            data, target = data.to(device), target.to(device)
            pred = model(data)

            loss = loss_criterion(pred, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        epoch_loss = total_loss / len(train_data)
        losses.append(epoch_loss)
        run_utils.write_values(run_dir / "stage2_loss.txt", losses)
        run_utils.plot_curve(losses, "Stage2 DINO Loss", "loss", run_dir / "stage2_loss.png")

        torch.save(
            {
                "epoch": epoch,
                "loss": epoch_loss,
                "args": vars(args),
                "classes": train_dataset.classes,
                "model": model.state_dict(),
            },
            latest_model_path,
        )
        run_utils.mirror_weight_to_weights(
            latest_model_path,
            "stage2",
            "latest",
            run_dir=run_dir,
        )

        should_eval = args.eval_interval > 0 and (epoch % args.eval_interval == 0 or epoch == args.max_epoch)
        if should_eval:
            top1, top5 = evaluate(model, eval_data, device, len(train_dataset.classes))
            top1_values.append(top1)
            top5_values.append(top5)
            run_utils.write_values(run_dir / "stage2_top1_acc.txt", top1_values)
            run_utils.write_values(run_dir / "stage2_top5_acc.txt", top5_values)
            run_utils.plot_curve(top1_values, "Stage2 DINO Top1 Accuracy", "top1 acc (%)", run_dir / "stage2_top1_acc.png")
            run_utils.plot_curve(top5_values, "Stage2 DINO Top5 Accuracy", "top5 acc (%)", run_dir / "stage2_top5_acc.png")
            is_best = top1 > best_top1 or (top1 == best_top1 and epoch_loss < best_loss)
        else:
            top1, top5 = None, None
            is_best = best_top1 < 0 and epoch_loss < best_loss

        if is_best:
            if top1 is not None:
                best_top1 = top1
            best_loss = epoch_loss
            torch.save(
                {
                    "epoch": epoch,
                    "loss": best_loss,
                    "args": vars(args),
                    "classes": train_dataset.classes,
                    "model": model.state_dict(),
                },
                best_model_path,
            )
            best_weight_targets = run_utils.mirror_weight_to_weights(
                best_model_path,
                "stage2",
                "best",
                run_dir=run_dir,
            )
            run_utils.write_best_summary(
                run_dir,
                [
                    f"best_epoch: {epoch}",
                    f"best_loss: {best_loss}",
                    f"best_top1_acc: {best_top1 if best_top1 >= 0 else 'not_evaluated'}",
                    f"best_top5_acc: {top5 if top5 is not None else 'not_evaluated'}",
                    f"weights_path: {best_model_path}",
                    f"weights_mirror: {best_weight_targets[0]}",
                ],
            )

        best_mark = " *" if is_best else ""
        if top1 is None:
            print(f"epoch [{epoch:03d}/{args.max_epoch:03d}] loss={epoch_loss:.6f} best_loss={best_loss:.6f}{best_mark}")
        else:
            print(
                f"epoch [{epoch:03d}/{args.max_epoch:03d}] "
                f"loss={epoch_loss:.6f} top1={top1:.3f}% top5={top5:.3f}% "
                f"best_top1={best_top1:.3f}%{best_mark}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DINO stage2 classifier")
    parser.add_argument("--batch_size", default=32, type=int, help="batch size")
    parser.add_argument("--max_epoch", default=100, type=int, help="classifier training epochs")
    parser.add_argument("--pre_model", default=config.stage1_model, type=str, help="stage1 weights path, auto:stage1, or none")
    parser.add_argument("--num_workers", default=0, type=int, help="data loader workers")
    parser.add_argument("--eval_interval", default=1, type=int, help="evaluate every N epochs, 0 means loss only")
    parser.add_argument("--backbone", default=config.backbone_name, type=str, help="timm backbone name")
    parser.add_argument("--image_size", default=config.image_size, type=int, help="input image size")
    parser.add_argument("--dropout", default=0.0, type=float, help="classifier dropout rate")
    parser.add_argument("--train_encoder", action="store_true", help="fine tune the encoder instead of freezing it")
    parser.add_argument("--pretrained", action="store_true", help="initialize timm backbone with ImageNet weights before loading stage1")
    parser.add_argument("--lr", default=1e-3, type=float, help="learning rate")
    parser.add_argument("--weight_decay", default=0.05, type=float, help="weight decay")
    parser.add_argument("--device", "--gpu", dest="device", default=None, type=str, help="device to use, e.g. 0, cuda:0, cpu, or -1")

    args = parser.parse_args()
    train(args)
