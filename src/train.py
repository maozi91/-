"""训练入口。

用法示例::

    python src/train.py --model resnet18 --aug strong --imbalance none
    python src/train.py --model vgg16 --aug basic --epochs 30

训练完成后会在 ``runs/<实验名>/`` 下产出：
    best.pt / last.pt      模型权重
    history.json           每个 epoch 的 loss / acc / macro-F1 / 学习率
    metrics.json           测试集指标（准确率、宏 F1、混淆矩阵、每类 P/R/F1）
    train.log              运行日志
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import FIG_DIR, RUNS_DIR, TrainConfig  # noqa: E402
from datasets import build_dataloaders  # noqa: E402
from engine import WarmupCosine, build_criterion, evaluate, train_one_epoch  # noqa: E402
from models import build_model, count_parameters  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


class Logger:
    """同时写控制台与文件的最简日志器。"""

    def __init__(self, path: Path):
        self.fh = open(path, "a", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="生活垃圾分类 —— 训练脚本")
    p.add_argument("--model", default="resnet18", help="resnet18 / vgg16 / efficientnet_b0 ...")
    p.add_argument("--aug", default="strong", choices=["none", "basic", "strong"])
    p.add_argument("--imbalance", default="none", choices=["none", "weights", "sampler"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=6, help="验证集宏 F1 连续不提升的容忍轮数")
    p.add_argument("--tag", default="", help="实验名后缀")
    p.add_argument("--no-pretrained", action="store_true", help="从零训练（对照实验）")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--out", default="")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    cfg = TrainConfig(
        model=args.model,
        aug=args.aug,
        imbalance=args.imbalance,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        img_size=args.img_size,
        num_workers=args.num_workers,
        seed=args.seed,
        amp=not args.no_amp,
        tag=args.tag,
        out_dir=args.out,
    )
    out_dir = cfg.resolve_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(out_dir / "train.log")

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"实验={cfg.run_name()} 设备={device} pretrained={not args.no_pretrained}")
    log(f"配置={cfg}")

    loaders, class_weights, counts = build_dataloaders(cfg)
    log(f"训练集类别分布={dict(sorted(counts.items()))}")
    log(f"类别权重={[round(w, 3) for w in class_weights.tolist()]}")

    model = build_model(cfg.model, pretrained=not args.no_pretrained).to(device)
    total_p, train_p = count_parameters(model)
    log(f"参数量={total_p/1e6:.2f}M (可训练 {train_p/1e6:.2f}M)")

    criterion = build_criterion(cfg, class_weights, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    steps_per_epoch = len(loaders["train"])
    total_steps = steps_per_epoch * cfg.epochs
    scheduler = WarmupCosine(optimizer, cfg.warmup_epochs * steps_per_epoch, total_steps, cfg.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_macro_f1": [], "lr": []}
    best_f1, best_epoch, bad_epochs = -1.0, 0, 0
    t_start = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, loaders["train"], criterion, optimizer, scaler, device, scheduler)
        val_metrics, *_ = evaluate(model, loaders["val"], criterion, device)
        lr_now = scheduler.get_last_lr()

        history["epoch"].append(epoch)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["acc"])
        history["val_macro_f1"].append(val_metrics["macro_f1"])
        history["lr"].append(lr_now)

        log(
            f"epoch {epoch:02d}/{cfg.epochs} "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} "
            f"val_f1={val_metrics['macro_f1']:.4f} lr={lr_now:.2e} "
            f"({time.time()-t0:.1f}s)"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1, best_epoch, bad_epochs = val_metrics["macro_f1"], epoch, 0
            torch.save(model.state_dict(), out_dir / "best.pt")
            log(f"  -> 新的最佳模型 (val macro-F1={best_f1:.4f}) 已保存")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                log(f"验证集 {args.patience} 轮未提升，提前停止")
                break

    torch.save(model.state_dict(), out_dir / "last.pt")
    elapsed = time.time() - t_start

    # 用最佳权重在测试集上评估
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    test_metrics, preds, probs, targets = evaluate(model, loaders["test"], criterion, device)

    peak_mem = (
        round(torch.cuda.max_memory_allocated() / 1024**2, 1) if device.type == "cuda" else 0.0
    )
    summary = {
        "run_name": cfg.run_name(),
        "config": cfg.__dict__,
        "pretrained": not args.no_pretrained,
        "params_million": round(total_p / 1e6, 2),
        "train_seconds": round(elapsed, 1),
        "seconds_per_epoch": round(elapsed / max(1, len(history["epoch"])), 1),
        "peak_mem_mb": peak_mem,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 4),
        "test": test_metrics,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
    }
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    np.savez(out_dir / "test_predictions.npz", preds=preds, probs=probs, targets=targets)

    log(
        f"完成：测试 acc={test_metrics['acc']:.4f} macro-F1={test_metrics['macro_f1']:.4f} "
        f"总耗时={elapsed/60:.1f}min 峰值显存={peak_mem}MB -> {out_dir}"
    )


if __name__ == "__main__":
    main()
