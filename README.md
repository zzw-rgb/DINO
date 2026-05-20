# DINO 自监督学习代码

这是一个基于 `timm` backbone 的 DINO 图像分类项目，仍然保留两阶段训练流程：

1. `trainstage1.py`：DINO 自监督预训练。每张图片生成 2 个 global view 和若干 local view，student 学习匹配 teacher 的软目标。
2. `trainstage2.py`：加载 stage1 的 student backbone，默认冻结 encoder，只训练线性分类头；也可以加 `--train_encoder` 微调整个模型。
3. `test.py`：在 `dataset/test` 上评估分类准确率。
4. `main.py`：对单张图片或文件夹图片做推理。

## Dataset

数据集使用 `ImageFolder` 结构，并且 `train` 和 `test` 下的类别文件夹需要一致：

```text
dataset/
├── train/
│   ├── butterfly/
│   ├── cow/
│   ├── elephant/
│   ├── sheep/
│   └── squirrel/
└── test/
    ├── butterfly/
    ├── cow/
    ├── elephant/
    ├── sheep/
    └── squirrel/
```

## Install

```powershell
pip install -r requirements.txt
```

## Stage 1: DINO Pretraining

```powershell
python trainstage1.py --batch_size 32 --max_epoch 5
```

指定显卡：

```powershell
python trainstage1.py --device 1 --batch_size 32 --max_epoch 5
```

常用参数：

```powershell
python trainstage1.py --backbone vit_tiny_patch16_224 --image_size 224 --local_crops_number 2
```

如果显存不够，可以降低 `--batch_size` 或 `--image_size`。默认 backbone 来自 `timm`，也可以换成其他支持 `num_classes=0` 的 timm 模型。

## Stage 2: Classifier Training

默认会自动加载最新一次 stage1 run 里的 `model_stage1_best.pth`：

```powershell
python trainstage2.py --batch_size 32 --max_epoch 5
```

指定显卡：

```powershell
python trainstage2.py --device 1 --batch_size 32 --max_epoch 5
```

手动指定 stage1 权重：

```powershell
python trainstage2.py --pre_model runs/stage1/20260519_173000_123456/model_stage1_best.pth
```

默认只训练分类头。如果想微调整个 encoder：

```powershell
python trainstage2.py --train_encoder
```

## Test

默认加载 `weights/model_stage2_best.pth`：

```powershell
python test.py --batch_size 32
```

指定显卡或强制 CPU：

```powershell
python test.py --device 1 --batch_size 32
python test.py --device cpu --batch_size 32
```

手动指定 stage2 权重：

```powershell
python test.py --pre_model weights/model_stage2_best.pth
```

## Predict Images

默认加载 `weights/model_stage2_best.pth`。

识别单张图片：

```powershell
python main.py --input_path your_image.jpg --mode image
```

批量识别文件夹：

```powershell
python main.py --input_path img_path --mode folder --no_show
```

保存带文字标注的结果图：

```powershell
python main.py --input_path img_path --mode folder --save_dir result --no_show
```

## Weights

每次训练仍会把完整记录保存在 `runs/stage1/...` 或 `runs/stage2/...`，同时会把权重同步到 `weights`：

```text
weights/model_stage1_best.pth
weights/model_stage1_latest.pth
weights/model_stage2_best.pth
weights/model_stage2_latest.pth
weights/stage1/<run_id>_best.pth
weights/stage1/<run_id>_latest.pth
weights/stage2/<run_id>_best.pth
weights/stage2/<run_id>_latest.pth
```

`model_*_best.pth` 会指向最近一次训练得到的最优权重；`weights/stage*/` 里会保留每次 run 的副本。
