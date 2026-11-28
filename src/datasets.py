"""数据加载：固定分层划分、数据增强策略、类别不平衡采样。

设计要点
--------
1. 划分只做一次并写入 ``data/splits.json``，之后所有实验复用同一份划分，
   避免"不同模型用了不同训练集"这种对比实验的致命错误。
2. 增强策略分三档（none / basic / strong），供消融实验直接切换。
3. 弱类 ``trash`` 只有 137 张，提供类别加权损失与过采样两种补偿方式。
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from PIL import Image

from config import (
    CLASS_NAMES,
    DATA_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CLASSES,
    SPLIT_FILE,
)

# ---------------------------------------------------------------- 划分


def _list_images(root: Path) -> list[tuple[str, int]]:
    """返回 [(相对路径, 标签)]，按类别字母序编号，与 CLASS_NAMES 对齐。"""
    items: list[tuple[str, int]] = []
    for label, cls in enumerate(CLASS_NAMES):
        cls_dir = root / cls
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"缺少类别目录: {cls_dir}")
        for img in sorted(cls_dir.iterdir()):
            if img.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                items.append((f"{cls}/{img.name}", label))
    return items


def make_splits(
    root: Path = DATA_DIR,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    force: bool = False,
) -> dict[str, list[list]]:
    """分层划分训练/验证/测试集（每类内部独立打乱），结果落盘。"""
    if SPLIT_FILE.exists() and not force:
        with open(SPLIT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    items = _list_images(root)
    by_class: dict[int, list[str]] = {i: [] for i in range(NUM_CLASSES)}
    for path, label in items:
        by_class[label].append(path)

    rng = random.Random(seed)
    train, val, test = [], [], []
    for label, paths in by_class.items():
        rng.shuffle(paths)
        n = len(paths)
        n_test = max(1, round(n * test_ratio))
        n_val = max(1, round(n * val_ratio))
        test += [[p, label] for p in paths[:n_test]]
        val += [[p, label] for p in paths[n_test : n_test + n_val]]
        train += [[p, label] for p in paths[n_test + n_val :]]

    for name, part in (("train", train), ("val", val), ("test", test)):
        rng.shuffle(part)

    splits = {"train": train, "val": val, "test": test}
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SPLIT_FILE, "w", encoding="utf-8") as f:
        json.dump(splits, f, ensure_ascii=False)
    print(
        f"[split] train={len(train)} val={len(val)} test={len(test)} "
        f"-> {SPLIT_FILE}"
    )
    return splits


# ---------------------------------------------------------------- 增强

def build_transforms(aug: str, img_size: int = 224, train: bool = True):
    """构造预处理流水线。

    none   : 仅缩放裁剪，用于证明"增强是否真的有用"的对照组
    basic  : 翻转 + 小角度旋转（TrashNet 常用基线）
    strong : RandAugment 风格的颜色/几何扰动 + 随机擦除
    """
    if not train or aug == "none":
        return transforms.Compose(
            [
                transforms.Resize(int(img_size * 1.14)),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    if aug == "basic":
        ops = [
            transforms.Resize(int(img_size * 1.14)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
        ]
    elif aug == "strong":
        ops = [
            transforms.RandomResizedCrop(img_size, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply(
                [transforms.RandomRotation(degrees=25, fill=0)], p=0.5
            ),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3)], p=0.2
            ),
        ]
    else:
        raise ValueError(f"未知的增强策略: {aug}")

    ops += [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    if aug == "strong":
        ops.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)))
    return transforms.Compose(ops)


# ---------------------------------------------------------------- Dataset

class TrashDataset(Dataset):
    """读取 splits.json 中给定子集，返回 (图像张量, 标签)。"""

    def __init__(self, subset: str, transform, root: Path = DATA_DIR):
        with open(SPLIT_FILE, "r", encoding="utf-8") as f:
            splits = json.load(f)
        self.items: list[list] = splits[subset]
        self.root = root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        rel_path, label = self.items[idx]
        img = Image.open(self.root / rel_path).convert("RGB")
        return self.transform(img), label


# ---------------------------------------------------------------- DataLoader

def build_dataloaders(cfg, root: Path = DATA_DIR):
    """按配置返回 train/val/test 三个 DataLoader 及类别权重。"""
    make_splits(root, val_ratio=cfg.val_ratio, test_ratio=cfg.test_ratio, seed=cfg.seed)

    ds_train = TrashDataset("train", build_transforms(cfg.aug, cfg.img_size, True), root)
    ds_val = TrashDataset("val", build_transforms(cfg.aug, cfg.img_size, False), root)
    ds_test = TrashDataset("test", build_transforms(cfg.aug, cfg.img_size, False), root)

    # 训练集类别计数与权重（用于加权损失 / 过采样）
    labels = [lb for _, lb in ds_train.items]
    counts = Counter(labels)
    n_total = len(labels)
    class_weights = torch.tensor(
        [n_total / (NUM_CLASSES * counts.get(i, 1)) for i in range(NUM_CLASSES)],
        dtype=torch.float32,
    )

    sampler = None
    shuffle = True
    if cfg.imbalance == "sampler":
        sample_w = [class_weights[lb] for lb in labels]
        sampler = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)
        shuffle = False

    common = dict(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    loaders = {
        "train": DataLoader(ds_train, sampler=sampler, shuffle=shuffle if sampler is None else False, **common),
        "val": DataLoader(ds_val, shuffle=False, **common),
        "test": DataLoader(ds_test, shuffle=False, **common),
    }
    return loaders, class_weights, counts


def denormalize(t: torch.Tensor) -> torch.Tensor:
    """反归一化回 [0,1]，用于可视化。"""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t.cpu() * std + mean).clamp(0, 1)
