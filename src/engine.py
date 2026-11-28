"""训练与评估核心循环（与具体脚本解耦，便于 train/evaluate 复用）。"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from config import NUM_CLASSES


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, scheduler=None):
    """跑一个 epoch，返回 (平均损失, 准确率)。"""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler is not None):
            outputs = model(images)
            loss = criterion(outputs, targets)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if scheduler is not None:           # 按 step 更新的 warmup
            scheduler.step()

        total_loss += loss.item() * targets.size(0)
        correct += (outputs.argmax(1) == targets).sum().item()
        total += targets.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """在给定数据上推理，返回指标字典与原始预测。"""
    model.eval()
    total_loss, total = 0.0, 0
    all_logits, all_targets = [], []
    t0 = time.time()
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(images)
        loss = criterion(outputs, targets)
        total_loss += loss.item() * targets.size(0)
        total += targets.size(0)
        all_logits.append(outputs.float().cpu())
        all_targets.append(targets.cpu())

    logits = torch.cat(all_logits)
    targets_np = torch.cat(all_targets).numpy()
    probs = torch.softmax(logits, dim=1).numpy()
    preds = logits.argmax(1).numpy()

    acc = accuracy_score(targets_np, preds)
    macro_f1 = f1_score(targets_np, preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(targets_np, preds, average="weighted", zero_division=0)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets_np, preds, labels=list(range(NUM_CLASSES)), zero_division=0
    )
    cm = confusion_matrix(targets_np, preds, labels=list(range(NUM_CLASSES)))

    metrics = {
        "loss": total_loss / total,
        "acc": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1": f1.tolist(),
            "support": support.tolist(),
        },
        "confusion_matrix": cm.tolist(),
        "infer_seconds": time.time() - t0,
        "n_samples": int(total),
    }
    return metrics, preds, probs, targets_np


def build_criterion(cfg, class_weights: torch.Tensor, device):
    """根据不平衡策略构造损失函数。

    - none    : 普通交叉熵
    - weights : 按类别频率的倒数加权（代价敏感学习）
    - sampler : 在 DataLoader 层过采样，损失保持普通交叉熵
    """
    if cfg.imbalance == "weights":
        weight = class_weights.to(device)
    else:
        weight = None
    return nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)


class WarmupCosine:
    """线性 warmup + 余弦退火的步级学习率调度器。"""

    def __init__(self, optimizer, warmup_steps: int, total_steps: int, base_lr: float, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_steps = max(1, warmup_steps)
        self.total_steps = max(self.warmup_steps + 1, total_steps)
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.step_num = 0

    def step(self) -> None:
        self.step_num += 1
        if self.step_num <= self.warmup_steps:
            lr = self.base_lr * self.step_num / self.warmup_steps
        else:
            progress = (self.step_num - self.warmup_steps) / (
                self.total_steps - self.warmup_steps
            )
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
                1 + np.cos(np.pi * min(progress, 1.0))
            )
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def get_last_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]
