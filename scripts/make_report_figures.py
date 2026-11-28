"""汇总所有实验指标，生成对比图、训练曲线、结果表格（报告与 PPT 直接引用）。"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import CLASS_NAMES, FIG_DIR, RUNS_DIR, SPLIT_FILE  # noqa: E402
from plotting import (  # noqa: E402
    plot_class_distribution,
    plot_metric_bars,
    plot_per_class_f1,
    plot_training_curves,
)

DISPLAY = {
    "resnet18": "ResNet18",
    "vgg16": "VGG16",
    "efficientnet_b0": "EfficientNet-B0",
    "mobilenet_v3_large": "MobileNetV3-L",
}
AUG_ZH = {"none": "无增强", "basic": "基础增强", "strong": "强增强"}
IMB_ZH = {"none": "无处理", "weights": "类别加权", "sampler": "过采样"}


def load_all() -> dict[str, dict]:
    results = {}
    for d in sorted(RUNS_DIR.iterdir()) if RUNS_DIR.exists() else []:
        m = d / "metrics.json"
        if m.exists():
            with open(m, "r", encoding="utf-8") as f:
                results[d.name] = json.load(f)
    return results


def rows_for(results: dict, names: list[str], label_fn) -> list[dict]:
    rows = []
    for n in names:
        if n not in results:
            continue
        t = results[n]["test"]
        rows.append(
            {
                "name": label_fn(n),
                "acc": t["acc"],
                "macro_f1": t["macro_f1"],
                "weighted_f1": t["weighted_f1"],
            }
        )
    return rows


def main() -> None:
    results = load_all()
    if not results:
        raise SystemExit("runs/ 下没有 metrics.json，请先跑实验")

    print(f"发现 {len(results)} 个实验: {list(results)}")

    # 1) 数据集类别分布
    if SPLIT_FILE.exists():
        with open(SPLIT_FILE, "r", encoding="utf-8") as f:
            splits = json.load(f)
        counts = Counter(lb for _, lb in splits["train"])
        total = Counter()
        for part in splits.values():
            total.update(lb for _, lb in part)
        plot_class_distribution(total, FIG_DIR / "class_distribution.png")
        print("类别分布:", dict(total))

    # 2) 每个实验的训练曲线
    for name, s in results.items():
        hist_path = RUNS_DIR / name / "history.json"
        if hist_path.exists():
            with open(hist_path, "r", encoding="utf-8") as f:
                hist = json.load(f)
            plot_training_curves(hist, FIG_DIR / f"curves_{name}.png", title=f"{name} 训练过程")

    # 3) 架构对比
    main_names = [n for n in results if n.endswith("_strong_none") and n.split("_strong")[0] in DISPLAY]
    order = [f"{m}_strong_none" for m in DISPLAY if f"{m}_strong_none" in results]
    if order:
        rows = rows_for(results, order, lambda n: DISPLAY[n.split("_strong")[0]])
        plot_metric_bars(rows, FIG_DIR / "compare_models.png", xlabel="骨干网络", title="三种 CNN 骨干性能对比（强增强，最多 20 epoch）")
        # 每类 F1 对比（多模型并排，用于说明弱类）
        for n in order:
            plot_per_class_f1(results[n]["test"]["per_class"], FIG_DIR / f"perclass_{n}.png")

    # 4) 数据增强消融
    aug_order = [f"resnet18_{a}_none" for a in ("none", "basic", "strong")]
    if all(n in results for n in aug_order):
        rows = rows_for(results, aug_order, lambda n: AUG_ZH[n.split("_")[1]])
        plot_metric_bars(rows, FIG_DIR / "ablation_aug.png", xlabel="数据增强策略", title="数据增强消融（ResNet18）")

    # 5) 类别不平衡消融
    imb_order = [f"resnet18_strong_{i}" for i in ("none", "weights", "sampler")]
    if all(n in results for n in imb_order):
        rows = rows_for(results, imb_order, lambda n: IMB_ZH[n.split("_")[2]])
        plot_metric_bars(rows, FIG_DIR / "ablation_imbalance.png", xlabel="不平衡处理方式", title="类别不平衡消融（ResNet18 + 强增强）")

    # 6) 汇总表（markdown + csv）
    header = "| 实验 | 骨干 | 增强 | 不平衡 | 参数量(M) | 峰值显存(MB) | 训练时长(min) | 测试准确率 | 宏F1 | 加权F1 |"
    sep = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    lines = [header, sep]
    csv_lines = ["run,model,aug,imbalance,params_m,train_min,peak_mem_mb,acc,macro_f1,weighted_f1"]
    for name, s in sorted(results.items()):
        c = s["config"]
        t = s["test"]
        lines.append(
            f"| {name} | {c['model']} | {c['aug']} | {c['imbalance']} | "
            f"{s['params_million']} | {s['peak_mem_mb']} | {s['train_seconds']/60:.1f} | "
            f"{t['acc']:.4f} | {t['macro_f1']:.4f} | {t['weighted_f1']:.4f} |"
        )
        csv_lines.append(
            f"{name},{c['model']},{c['aug']},{c['imbalance']},{s['params_million']},"
            f"{s['train_seconds']/60:.1f},{s['peak_mem_mb']},{t['acc']:.4f},{t['macro_f1']:.4f},{t['weighted_f1']:.4f}"
        )
    (FIG_DIR / "results_table.md").write_text("\n".join(lines), encoding="utf-8")
    (FIG_DIR / "results_table.csv").write_text("\n".join(csv_lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n图表与表格已输出到 {FIG_DIR}")


if __name__ == "__main__":
    main()
