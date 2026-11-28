"""批量实验编排：一次跑完"架构对比 / 数据增强消融 / 类别不平衡消融"。

用法::

    python scripts/run_experiments.py --phase main      # 3 个骨干对比
    python scripts/run_experiments.py --phase ablation  # 增强 + 不平衡消融
    python scripts/run_experiments.py --phase all       # 全部 7 组

每个实验输出到 runs/<模型>_<增强>_<不平衡>/，已完成的实验会自动跳过，
因此中途中断后重跑该脚本即可续做。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
PY = sys.executable

# (模型, 增强, 不平衡)
PHASES: dict[str, list[tuple[str, str, str]]] = {
    "main": [
        ("resnet18", "strong", "none"),
        ("vgg16", "strong", "none"),
        ("efficientnet_b0", "strong", "none"),
    ],
    "aug": [
        ("resnet18", "none", "none"),
        ("resnet18", "basic", "none"),
    ],
    "imbalance": [
        ("resnet18", "strong", "weights"),
        ("resnet18", "strong", "sampler"),
    ],
}
PHASES["ablation"] = PHASES["aug"] + PHASES["imbalance"]
PHASES["all"] = PHASES["main"] + PHASES["ablation"]


def run_name(model: str, aug: str, imb: str) -> str:
    return f"{model}_{aug}_{imb}"


def main() -> None:
    p = argparse.ArgumentParser(description="批量训练实验")
    p.add_argument("--phase", default="all", choices=list(PHASES))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--only", default="", help="只跑名字包含该子串的实验")
    p.add_argument("--force", action="store_true", help="已完成也重跑")
    args = p.parse_args()

    jobs = PHASES[args.phase]
    if args.only:
        jobs = [j for j in jobs if args.only in run_name(*j)]

    log_path = RUNS_DIR / "_batch.log"
    RUNS_DIR.mkdir(exist_ok=True)
    t_all = time.time()

    for i, (model, aug, imb) in enumerate(jobs, 1):
        name = run_name(model, aug, imb)
        done = RUNS_DIR / name / "metrics.json"
        if done.exists() and not args.force:
            print(f"[{i}/{len(jobs)}] {name} 已完成，跳过", flush=True)
            continue

        cmd = [
            PY, str(ROOT / "src" / "train.py"),
            "--model", model, "--aug", aug, "--imbalance", imb,
            "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
        ]
        print(f"[{i}/{len(jobs)}] 开始 {name}: {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        with open(log_path, "a", encoding="utf-8") as logf:
            logf.write(f"\n=== {time.strftime('%H:%M:%S')} {name} ===\n")
            logf.flush()
            proc = subprocess.run(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT)
        status = "成功" if proc.returncode == 0 else f"失败(code={proc.returncode})"
        print(f"[{i}/{len(jobs)}] {name} {status}，耗时 {(time.time()-t0)/60:.1f} 分钟", flush=True)

    print(f"全部结束，总耗时 {(time.time()-t_all)/60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
