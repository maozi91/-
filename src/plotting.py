"""可视化工具：统一字体、配色与尺寸，产出报告 / PPT 直接可用的图。"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import CLASS_COLORS, CLASS_NAMES, CLASS_NAMES_ZH, FIG_DIR

# 中文显示：Windows 自带字体，避免出现方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

PALETTE = ["#1F4E79", "#2E75B6", "#5B9BD5", "#A5A5A5", "#C00000", "#ED7D31"]


def zh_labels() -> list[str]:
    return [f"{CLASS_NAMES_ZH[c]}\n({c})" for c in CLASS_NAMES]


def plot_training_curves(history: dict, out: Path, title: str = "") -> Path:
    """三联图：损失、准确率、验证集宏 F1。"""
    epochs = history["epoch"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

    axes[0].plot(epochs, history["train_loss"], color=PALETTE[0], label="训练损失")
    axes[0].plot(epochs, history["val_loss"], color=PALETTE[4], label="验证损失")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("交叉熵损失")
    axes[0].set_title("(a) 损失曲线")
    axes[0].legend(frameon=False)

    axes[1].plot(epochs, history["train_acc"], color=PALETTE[0], label="训练准确率")
    axes[1].plot(epochs, history["val_acc"], color=PALETTE[1], label="验证准确率")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("准确率")
    axes[1].set_title("(b) 准确率曲线")
    axes[1].legend(frameon=False)

    axes[2].plot(epochs, history["val_macro_f1"], color=PALETTE[2])
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("宏平均 F1")
    axes[2].set_title("(c) 验证集宏 F1")

    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_confusion_matrix(cm: np.ndarray, out: Path, title: str = "") -> Path:
    """左：计数矩阵；右：按行归一化（召回率视角）。"""
    labels = zh_labels()
    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, data, sub, fmt in (
        (axes[0], cm, "(a) 预测数量", "d"),
        (axes[1], norm, "(b) 行归一化（召回率）", ".2f"),
    ):
        im = ax.imshow(data, cmap="Blues", vmin=0, vmax=data.max())
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        ax.set_title(sub)
        thresh = data.max() / 2.0
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                ax.text(
                    j, i, format(data[i, j], fmt),
                    ha="center", va="center", fontsize=8,
                    color="white" if data[i, j] > thresh else "#333333",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_metric_bars(rows: list[dict], out: Path, xlabel: str = "", title: str = "") -> Path:
    """分组柱状图：准确率 / 宏 F1 / 加权 F1。

    rows: [{'name': 显示名, 'acc':..., 'macro_f1':..., 'weighted_f1':...}, ...]
    """
    names = [r["name"] for r in rows]
    metrics = [
        ("acc", "测试准确率", PALETTE[0]),
        ("macro_f1", "宏平均 F1", PALETTE[1]),
        ("weighted_f1", "加权 F1", PALETTE[2]),
    ]
    x = np.arange(len(names))
    width = 0.26
    fig, ax = plt.subplots(figsize=(max(7, 2.0 * len(names)), 4.0))
    for k, (key, label, color) in enumerate(metrics):
        vals = [r[key] for r in rows]
        bars = ax.bar(x + (k - 1) * width, vals, width, label=label, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}",
                    ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("指标值")
    # 纵轴从略低于最小值处起始，否则 0.87 与 0.92 的差别在视觉上被压平
    all_vals = [r[k] for r in rows for k, _, _ in metrics]
    y0 = max(0.0, min(all_vals) - 0.06)
    ax.set_ylim(y0, 1.02)
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_per_class_f1(per_class: dict, out: Path, title: str = "") -> Path:
    """每类 F1 柱状图，并标出样本数，直观显示弱类。"""
    labels = [CLASS_NAMES_ZH[c] for c in CLASS_NAMES]
    f1 = per_class["f1"]
    support = per_class["support"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.bar(labels, f1, color=PALETTE[: len(labels)])
    for b, v, s in zip(bars, f1, support):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}\nn={s}",
                ha="center", fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.axhline(np.mean(f1), color="#999999", ls="--", lw=1)
    ax.set_ylabel("F1 分数")
    ax.set_title(title or "各类别 F1 分数（虚线为宏平均）")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_image_grid(
    images: list[np.ndarray],
    titles: list[str],
    out: Path,
    ncols: int = 4,
    title: str = "",
    figsize_scale: float = 2.6,
) -> Path:
    """通用图片网格（Grad-CAM、错例分析都用它）。images 为 [0,1] 的 RGB 浮点数组。"""
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(figsize_scale * ncols, figsize_scale * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, img, t in zip(axes, images, titles):
        ax.imshow(img)
        ax.set_title(t, fontsize=8)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_class_distribution(counts: dict, out: Path) -> Path:
    """类别分布图，说明数据集不平衡情况。"""
    names = [CLASS_NAMES_ZH[c] for c in CLASS_NAMES]
    vals = [counts.get(str(i), counts.get(i, 0)) for i in range(len(CLASS_NAMES))]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bars = ax.bar(names, vals, color=PALETTE[: len(names)])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 6, str(v), ha="center", fontsize=9)
    ax.set_ylabel("图片数量")
    ax.set_title(f"TrashNet 全量数据集类别分布（共 {sum(vals)} 张）")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
