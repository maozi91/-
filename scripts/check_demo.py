"""无界面验证 Demo 推理链路：加载最优权重，跑 demo_samples 全部 12 张图。"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from demo_app import Predictor, discover_runs  # noqa: E402

runs = discover_runs()
best = max(runs.items(), key=lambda kv: float(kv[0].split("acc=")[1].rstrip(")")))
print("selected:", best[0])
pred = Predictor(best[1])

ok, top1 = 0, 0
for f in sorted((ROOT / "demo_samples").glob("*.jpg")):
    md, cam, probs = pred.predict(Image.open(f).convert("RGB"))
    ok += 1
    items = sorted(probs.items(), key=lambda kv: -kv[1])
    label, score = items[0]
    if ok <= 4:
        print(f"  {f.name:14s} -> {label} ({score:.3f})  cam_shape={None if cam is None else np.asarray(cam).shape}")
    # 中文文件名即真值
    truth = f.stem.split("_")[0]
    if truth in md:
        top1 += 1
print(f"predictions ok={ok}/12, 与文件名真值一致={top1}/12")
