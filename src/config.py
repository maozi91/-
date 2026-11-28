"""全局配置：路径、类别定义、训练超参数。

本文件是工程的唯一配置入口，所有脚本（train / evaluate / gradcam / demo）
都从这里读取类别顺序与标签映射，保证训练与推理阶段标签语义一致。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- 路径
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "dataset-resized"      # 解压后的图片目录
SPLIT_FILE = PROJECT_ROOT / "data" / "splits.json"        # 固定划分，保证可复现
RUNS_DIR = PROJECT_ROOT / "runs"                          # 权重 / 日志 / 指标
FIG_DIR = PROJECT_ROOT / "figures"                        # 报告与 PPT 用图

for _d in (RUNS_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 标签
# 顺序必须与 ImageFolder 的字母序一致，否则标签会错位。
CLASS_NAMES: list[str] = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
NUM_CLASSES: int = len(CLASS_NAMES)

CLASS_NAMES_ZH: dict[str, str] = {
    "cardboard": "纸板",
    "glass": "玻璃",
    "metal": "金属",
    "paper": "纸张",
    "plastic": "塑料",
    "trash": "其他垃圾",
}

# 细粒度 6 类 -> 生活垃圾分类四大类（GB/T 19095 城镇生活垃圾分类口径）
CLASS_TO_COARSE: dict[str, str] = {
    "cardboard": "可回收物",
    "glass": "可回收物",
    "metal": "可回收物",
    "paper": "可回收物",
    "plastic": "可回收物",
    "trash": "其他垃圾",
}
COARSE_NAMES: list[str] = ["可回收物", "其他垃圾"]

# 颜色（报告图表 / Demo 高亮用），固定语义，避免不同图表颜色不一致
CLASS_COLORS: dict[str, str] = {
    "可回收物": "#2E7D32",
    "其他垃圾": "#EF6C00",
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class TrainConfig:
    """单次训练实验的全部超参数。"""

    # 实验标识（决定输出目录名）
    model: str = "resnet18"
    aug: str = "strong"           # none | basic | strong
    imbalance: str = "none"       # none | weights | sampler
    tag: str = ""                 # 附加后缀，用于区分同配置的重复实验

    # 训练
    epochs: int = 20
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 5e-4
    label_smoothing: float = 0.1
    warmup_epochs: int = 2
    num_workers: int = 4
    seed: int = 42
    amp: bool = True

    # 数据
    img_size: int = 224
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # 输出
    out_dir: str = ""

    def run_name(self) -> str:
        """根据配置生成唯一的实验名，例如 resnet18_strong_none。"""
        name = f"{self.model}_{self.aug}_{self.imbalance}"
        return f"{name}_{self.tag}" if self.tag else name

    def resolve_out_dir(self) -> Path:
        return Path(self.out_dir) if self.out_dir else RUNS_DIR / self.run_name()
