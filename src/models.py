"""模型定义：统一用 torchvision 的 ImageNet 预训练骨干，只替换分类头。

选择这三种网络是作业要求的对比维度：
- ResNet18        : 残差连接，参数量 11.7M，速度最快
- VGG16           : 经典深层直筒结构，参数量 138M，显存与耗时最大
- EfficientNet-B0 : 复合缩放 + MBConv，参数量 5.3M，精度/算力比最高
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from config import NUM_CLASSES


def _replace_head(model: nn.Module, name: str, num_classes: int) -> nn.Module:
    """按网络结构替换最后的全连接层。"""
    if name.startswith("resnet") or name.startswith("mobilenet"):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif name.startswith("vgg"):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif name.startswith("efficientnet"):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"未适配的网络结构: {name}")
    return model


def build_model(
    name: str = "resnet18",
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
) -> nn.Module:
    """构建模型。

    Args:
        name: torchvision 中的模型名。
        num_classes: 分类数。
        pretrained: 是否加载 ImageNet 预训练权重（论文里对应"迁移学习"）。
    """
    weights = "DEFAULT" if pretrained else None
    try:
        model = models.get_model(name, weights=weights)
    except Exception as exc:  # 旧版本 torchvision 的兜底路径
        raise RuntimeError(f"无法构建模型 {name}: {exc}") from exc
    return _replace_head(model, name, num_classes)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """返回 (总参数量, 可训练参数量)。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_target_layer(model: nn.Module) -> nn.Module:
    """返回最后一个卷积层，供 Grad-CAM 挂 hook。

    通过遍历 named_modules 取最后一个 Conv2d，可同时兼容 ResNet / VGG /
    EfficientNet，无需为每种网络手写层名。
    """
    target = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            target = module
    if target is None:
        raise RuntimeError("模型中未找到卷积层，无法生成 Grad-CAM")
    return target
