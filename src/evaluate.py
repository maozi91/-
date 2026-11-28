"""单模型评估：混淆矩阵、分类报告、错例分析、Grad-CAM 图。"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CLASS_NAMES, CLASS_NAMES_ZH, FIG_DIR, RUNS_DIR, TrainConfig  # noqa: E402
from datasets import build_dataloaders, denormalize  # noqa: E402
from engine import build_criterion, evaluate  # noqa: E402
from gradcam import GradCAM, overlay_cam  # noqa: E402
from models import build_model  # noqa: E402
from plotting import (  # noqa: E402
    plot_confusion_matrix,
    plot_image_grid,
    plot_per_class_f1,
)


def load_run(run_dir: Path, device):
    """从 metrics.json 读取配置并还原模型。"""
    with open(run_dir / "metrics.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    cfg_dict = summary["config"]
    cfg = TrainConfig(**{k: v for k, v in cfg_dict.items() if k in TrainConfig.__dataclass_fields__})
    model = build_model(cfg.model, pretrained=False).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    model.eval()
    return model, cfg, summary


def main() -> None:
    p = argparse.ArgumentParser(description="单模型评估 + 可解释性图")
    p.add_argument("--run", required=True, help="runs/ 下的实验目录，如 runs/resnet18_strong_none")
    p.add_argument("--gradcam", action="store_true", help="是否生成 Grad-CAM 图")
    args = p.parse_args()

    run_dir = RUNS_DIR / args.run if "/" not in args.run else Path(args.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _ = load_run(run_dir, device)
    loaders, class_weights, _ = build_dataloaders(cfg)
    criterion = build_criterion(cfg, class_weights, device)

    metrics, preds, probs, targets = evaluate(model, loaders["test"], criterion, device)
    name = cfg.run_name()

    # 1) 混淆矩阵
    cm = np.array(metrics["confusion_matrix"])
    plot_confusion_matrix(cm, FIG_DIR / f"cm_{name}.png", title=f"{name} 测试集混淆矩阵（acc={metrics['acc']:.4f}）")

    # 2) 每类 F1
    plot_per_class_f1(metrics["per_class"], FIG_DIR / f"perclass_{name}.png", title=f"{name} 各类别 F1")

    # 3) 文本分类报告
    lines = [f"实验: {name}", f"测试集准确率: {metrics['acc']:.4f}",
             f"宏平均 F1: {metrics['macro_f1']:.4f}", f"加权 F1: {metrics['weighted_f1']:.4f}", ""]
    lines.append(f"{'类别':<12}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    for i, cls in enumerate(CLASS_NAMES):
        pc = metrics["per_class"]
        lines.append(
            f"{CLASS_NAMES_ZH[cls]:<12}{pc['precision'][i]:>10.4f}{pc['recall'][i]:>10.4f}"
            f"{pc['f1'][i]:>10.4f}{pc['support'][i]:>10}"
        )
    (run_dir / "classification_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    # 4) 错例分析：取前 8 个错误样本
    ds = loaders["test"].dataset
    wrong_idx = np.where(preds != targets)[0]
    images, titles = [], []
    for idx in wrong_idx[:8]:
        img_t, label = ds[idx]
        images.append(denormalize(img_t).permute(1, 2, 0).numpy())
        titles.append(
            f"真值: {CLASS_NAMES_ZH[CLASS_NAMES[label]]}\n预测: {CLASS_NAMES_ZH[CLASS_NAMES[preds[idx]]]} "
            f"(p={probs[idx][preds[idx]]:.2f})"
        )
    if images:
        plot_image_grid(images, titles, FIG_DIR / f"errors_{name}.png", ncols=4,
                        title=f"{name} 典型错例（测试集共 {len(wrong_idx)} 个错误）")

    # 5) Grad-CAM：按混淆矩阵挑最容易混淆的 4 组 + 2 个正确样本
    if args.gradcam:
        cam_engine = GradCAM(model, device)
        images, titles = [], []
        picked = []
        for t in range(len(CLASS_NAMES)):
            idxs = np.where((targets == t) & (preds == t))[0]
            if len(idxs):
                picked.append(int(idxs[0]))
        for t in range(len(CLASS_NAMES)):
            idxs = np.where((targets == t) & (preds != t))[0]
            if len(idxs):
                picked.append(int(idxs[0]))
        for idx in picked:
            img_t, label = ds[idx]
            batch = img_t.unsqueeze(0)
            cam = cam_engine(batch, class_idx=int(label))[0]
            base = denormalize(img_t).permute(1, 2, 0).numpy()
            images.append(overlay_cam(base, cam))
            correct = "正确" if preds[idx] == label else "错误"
            titles.append(
                f"真值: {CLASS_NAMES_ZH[CLASS_NAMES[label]]}\n预测: {CLASS_NAMES_ZH[CLASS_NAMES[preds[idx]]]} ({correct})"
            )
        plot_image_grid(images, titles, FIG_DIR / f"gradcam_{name}.png", ncols=4,
                        title=f"{name} Grad-CAM 关注区域（红=高响应）")
        cam_engine.remove_hooks()

    print(f"图表已保存到 {FIG_DIR}")


if __name__ == "__main__":
    main()
