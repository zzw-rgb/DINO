import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class TimmBackbone(nn.Module):
    """使用 timm 构建特征提取器，输出形状为 B x C。"""

    def __init__(self, name="vit_tiny_patch16_224", pretrained=False, image_size=224):
        super().__init__()
        try:
            self.encoder = timm.create_model(name, pretrained=pretrained, num_classes=0, img_size=image_size)
        except TypeError:
            self.encoder = timm.create_model(name, pretrained=pretrained, num_classes=0)
        self.out_dim = self.encoder.num_features

    def forward(self, x):
        x = self.encoder(x)
        if x.ndim == 4:
            x = x.mean(dim=(2, 3))
        elif x.ndim == 3:
            x = x[:, 0]
        return x


class DINOHead(nn.Module):
    """DINO 投影头。"""

    def __init__(self, in_dim, out_dim=8192, hidden_dim=2048, bottleneck_dim=256, layers=3):
        super().__init__()
        modules = []
        dim = in_dim

        for _ in range(layers - 1):
            modules += [nn.Linear(dim, hidden_dim), nn.GELU()]
            dim = hidden_dim
        modules.append(nn.Linear(dim, bottleneck_dim))

        self.mlp = nn.Sequential(*modules)
        self.mlp.apply(self._init_weights)

        last_layer = nn.Linear(bottleneck_dim, out_dim, bias=False)
        self._init_weights(last_layer)
        self.last_layer = nn.utils.parametrizations.weight_norm(
            last_layer
        )
        self.last_layer.parametrizations.weight.original0.data.fill_(1)
        self.last_layer.parametrizations.weight.original0.requires_grad = False

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.mlp(x)
        x = F.normalize(x, dim=-1)
        return self.last_layer(x)


class DINOBranch(nn.Module):
    """一个分支由 backbone 和投影头组成。"""

    def __init__(
        self,
        backbone_name="vit_tiny_patch16_224",
        image_size=224,
        out_dim=8192,
        pretrained=False,
        hidden_dim=2048,
        bottleneck_dim=256,
        nlayers=3,
        norm_last_layer=True,
    ):
        super().__init__()
        self.backbone = TimmBackbone(backbone_name, pretrained, image_size)
        self.head = DINOHead(
            self.backbone.out_dim,
            out_dim=out_dim,
            hidden_dim=hidden_dim,
            bottleneck_dim=bottleneck_dim,
            layers=nlayers,
        )

        if not norm_last_layer:
            self.head.last_layer.parametrizations.weight.original0.requires_grad = True

    def forward(self, x):
        x = self.backbone(x)
        return self.head(x)


class DINOModel(nn.Module):
    """DINO 的 student 和 teacher。"""

    def __init__(self, **kwargs):
        super().__init__()
        self.student = DINOBranch(**kwargs)
        self.teacher = DINOBranch(**kwargs)
        self.teacher.load_state_dict(self.student.state_dict())
        self.teacher.requires_grad_(False)

    def forward_student(self, views):
        return self.student(torch.cat(views, dim=0))

    @torch.no_grad()
    def forward_teacher(self, views):
        return self.teacher(torch.cat(views, dim=0))

    @torch.no_grad()
    def update_teacher(self, momentum):
        for student_param, teacher_param in zip(self.student.parameters(), self.teacher.parameters()):
            teacher_param.mul_(momentum).add_(student_param, alpha=1 - momentum)

        for student_buffer, teacher_buffer in zip(self.student.buffers(), self.teacher.buffers()):
            teacher_buffer.copy_(student_buffer)


class DINOClassifier(nn.Module):
    """第二阶段分类模型。"""

    def __init__(
        self,
        num_class,
        backbone_name="vit_tiny_patch16_224",
        image_size=224,
        pretrained=False,
        dropout=0.0,
        freeze_encoder=True,
    ):
        super().__init__()
        self.backbone = TimmBackbone(backbone_name, pretrained, image_size)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(self.backbone.out_dim, num_class)

        if freeze_encoder:
            self.backbone.requires_grad_(False)

    def forward(self, x):
        x = self.backbone(x)
        x = self.dropout(x)
        return self.fc(x)
