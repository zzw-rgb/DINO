import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from model import DINO
from utils import loaddataset
from utils import run_utils


def get_device(args):
    """优先使用命令行指定的 GPU；没有 CUDA 时自动回退到 CPU。"""
    return run_utils.get_device(args.device)


def cosine_scheduler(start_value, end_value, total_steps):
    """teacher momentum 从 start_value 平滑升到 end_value。"""
    if total_steps <= 1:
        return [end_value]
    return [
        end_value + 0.5 * (start_value - end_value) * (1 + math.cos(math.pi * step / (total_steps - 1)))
        for step in range(total_steps)
    ]


class DINOLoss(nn.Module):
    """DINO 损失函数。"""

    def __init__(self, out_dim=8192, student_temp=0.1, teacher_temp=0.04, center_momentum=0.9):
        super().__init__()
        self.student_temp = student_temp
        self.teacher_temp = teacher_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(self, student_output, teacher_output, student_views, teacher_views=2):
        teacher_raw = teacher_output
        student_output = (student_output / self.student_temp).chunk(student_views)
        teacher_output = F.softmax((teacher_output - self.center) / self.teacher_temp, dim=-1).detach()
        teacher_output = teacher_output.chunk(teacher_views)

        loss = 0.0
        count = 0
        for teacher_id, teacher_prob in enumerate(teacher_output):
            for student_id, student_logit in enumerate(student_output):
                if teacher_id == student_id:
                    continue
                loss += torch.sum(-teacher_prob * F.log_softmax(student_logit, dim=-1), dim=-1).mean()
                count += 1

        self.update_center(teacher_raw)
        return loss / count

    @torch.no_grad()
    def update_center(self, teacher_output):
        batch_center = teacher_output.mean(dim=0, keepdim=True)
        self.center.mul_(self.center_momentum).add_(batch_center, alpha=1 - self.center_momentum)


def save_checkpoint(path, model, criterion, args, epoch, loss):
    """保存 DINO 预训练权重；第二阶段会从 student 中提取 backbone。"""
    torch.save(
        {
            "epoch": epoch,
            "loss": loss,
            "args": vars(args),
            "backbone_name": args.backbone,
            "image_size": args.image_size,
            "out_dim": args.out_dim,
            "student": model.student.state_dict(),
            "teacher": model.teacher.state_dict(),
            "center": criterion.center.detach().cpu(),
        },
        path,
    )


def train(args):
    device = get_device(args)

    # DINO stage1 不使用类别标签，而是对每张图片生成多张随机视图做自监督学习。
    train_dataset = loaddataset.PreDataset(
        root=config.train_data_path,
        transform=loaddataset.DINOAugmentation(
            image_size=args.image_size,
            local_crops_number=args.local_crops_number,
        ),
    )
    train_data = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    if len(train_data) == 0:
        raise ValueError("batch_size is larger than the training set, please reduce --batch_size.")

    model = DINO.DINOModel(
        backbone_name=args.backbone,
        image_size=args.image_size,
        out_dim=args.out_dim,
        pretrained=args.pretrained,
        hidden_dim=args.hidden_dim,
        bottleneck_dim=args.bottleneck_dim,
        nlayers=args.head_layers,
        norm_last_layer=not args.no_norm_last_layer,
    ).to(device)

    criterion = DINOLoss(
        out_dim=args.out_dim,
        student_temp=args.student_temp,
        teacher_temp=args.teacher_temp,
        center_momentum=args.center_momentum,
    ).to(device)

    # 只有 student 参与梯度更新；teacher 由 EMA 自动跟随 student。
    optimizer = torch.optim.AdamW(
        [param for param in model.student.parameters() if param.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    momentum_schedule = cosine_scheduler(args.teacher_momentum, 1.0, args.max_epoch * len(train_data))

    run_dir = run_utils.create_run_dir("stage1")
    print(f"stage1 | device={device} | samples={len(train_dataset)} | batches={len(train_data)}")
    print(f"run_dir: {run_dir}")
    run_utils.save_model_structure(
        run_dir,
        model,
        args=args,
        extra={
            "classes": train_dataset.classes,
            "best_metric": "min_loss",
            "method": "DINO self-supervised pretraining with timm",
            "views_per_image": 2 + args.local_crops_number,
        },
    )

    losses = []
    best_loss = float("inf")
    best_model_path = run_dir / "model_stage1_best.pth"
    latest_model_path = run_dir / "model_stage1_latest.pth"
    global_step = 0

    for epoch in range(1, args.max_epoch + 1):
        model.train()
        total_loss = 0.0
        for views, _ in train_data:
            views = [view.to(device, non_blocking=True) for view in views]

            # student 看所有视图，teacher 只看前两个 global view。
            student_output = model.forward_student(views)
            with torch.no_grad():
                teacher_output = model.forward_teacher(views[:2])

            loss = criterion(
                student_output=student_output,
                teacher_output=teacher_output,
                student_views=len(views),
                teacher_views=2,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss is not finite: {loss.item()}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.student.parameters(), args.clip_grad)
            optimizer.step()

            # teacher momentum 越接近训练末期越接近 1，让 teacher 更稳定。
            model.update_teacher(momentum_schedule[global_step])
            global_step += 1

            total_loss += loss.detach().item()

        epoch_loss = total_loss / len(train_data)

        losses.append(epoch_loss)
        run_utils.write_values(run_dir / "stage1_loss.txt", losses)
        run_utils.plot_curve(losses, "Stage1 DINO Loss", "loss", run_dir / "stage1_loss.png")
        save_checkpoint(latest_model_path, model, criterion, args, epoch, epoch_loss)
        run_utils.mirror_weight_to_weights(
            latest_model_path,
            "stage1",
            "latest",
            run_dir=run_dir,
        )

        is_best = epoch_loss < best_loss
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_checkpoint(best_model_path, model, criterion, args, epoch, best_loss)
            best_weight_targets = run_utils.mirror_weight_to_weights(
                best_model_path,
                "stage1",
                "best",
                run_dir=run_dir,
            )
            run_utils.write_best_summary(
                run_dir,
                [
                    f"best_epoch: {epoch}",
                    f"best_loss: {best_loss}",
                    f"weights_path: {best_model_path}",
                    f"weights_mirror: {best_weight_targets[0]}",
                ],
            )

        best_mark = " *" if is_best else ""
        print(
            f"epoch [{epoch:03d}/{args.max_epoch:03d}] "
            f"loss={epoch_loss:.6f} best={best_loss:.6f} "
            f"teacher_m={momentum_schedule[global_step - 1]:.6f}{best_mark}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DINO stage1 with timm")
    parser.add_argument("--batch_size", default=32, type=int, help="batch size")
    parser.add_argument("--max_epoch", default=100, type=int, help="self-supervised pretraining epochs")
    parser.add_argument("--num_workers", default=0, type=int, help="data loader workers")
    parser.add_argument("--backbone", default=config.backbone_name, type=str, help="timm backbone name")
    parser.add_argument("--image_size", default=config.image_size, type=int, help="input image size")
    parser.add_argument("--local_crops_number", default=config.local_crops_number, type=int, help="number of student-only local crops")
    parser.add_argument("--out_dim", default=config.dino_out_dim, type=int, help="DINO head output dimension")
    parser.add_argument("--hidden_dim", default=2048, type=int, help="DINO head hidden dimension")
    parser.add_argument("--bottleneck_dim", default=256, type=int, help="DINO head bottleneck dimension")
    parser.add_argument("--head_layers", default=3, type=int, help="number of layers in DINO head")
    parser.add_argument("--student_temp", default=0.1, type=float, help="student temperature")
    parser.add_argument("--teacher_temp", default=0.04, type=float, help="teacher temperature")
    parser.add_argument("--center_momentum", default=0.9, type=float, help="center EMA momentum")
    parser.add_argument("--teacher_momentum", default=0.996, type=float, help="initial teacher EMA momentum")
    parser.add_argument("--lr", default=5e-4, type=float, help="learning rate")
    parser.add_argument("--weight_decay", default=0.04, type=float, help="weight decay")
    parser.add_argument("--clip_grad", default=3.0, type=float, help="gradient clipping max norm, 0 disables it")
    parser.add_argument("--device", "--gpu", dest="device", default=None, type=str, help="device to use, e.g. 0, cuda:0, cpu, or -1")
    parser.add_argument("--pretrained", action="store_true", help="initialize timm backbone with ImageNet weights")
    parser.add_argument("--no_norm_last_layer", action="store_true", help="do not freeze DINO head weight norm scale")

    args = parser.parse_args()
    train(args)
