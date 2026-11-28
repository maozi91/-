"""可交互 Demo：上传图片或调用摄像头，实时给出垃圾分类结果与 Grad-CAM 热力图。

启动::

    python src/demo_app.py                     # 默认加载测试准确率最高的实验
    python src/demo_app.py --run resnet18_strong_none --port 7860

浏览器打开 http://127.0.0.1:7860 即可使用。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (  # noqa: E402
    CLASS_NAMES,
    CLASS_NAMES_ZH,
    CLASS_TO_COARSE,
    CLASS_COLORS,
    FIG_DIR,
    PROJECT_ROOT,
    RUNS_DIR,
    TrainConfig,
)
from datasets import build_transforms, denormalize  # noqa: E402
from gradcam import GradCAM, overlay_cam  # noqa: E402
from models import build_model  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def discover_runs() -> dict[str, Path]:
    """扫描 runs/ 下所有含 best.pt 且训练完成的实验。"""
    found = {}
    for d in sorted(RUNS_DIR.iterdir()) if RUNS_DIR.exists() else []:
        if d.is_dir() and (d / "best.pt").exists() and (d / "metrics.json").exists():
            try:
                with open(d / "metrics.json", "r", encoding="utf-8") as f:
                    s = json.load(f)
                found[f"{s['run_name']} (acc={s['test']['acc']:.4f})"] = d
            except Exception:
                continue
    return found


class Predictor:
    """封装单个实验的模型、预处理与 Grad-CAM。"""

    def __init__(self, run_dir: Path):
        with open(run_dir / "metrics.json", "r", encoding="utf-8") as f:
            summary = json.load(f)
        cfg_dict = summary["config"]
        self.cfg = TrainConfig(
            **{k: v for k, v in cfg_dict.items() if k in TrainConfig.__dataclass_fields__}
        )
        self.summary = summary
        self.model = build_model(self.cfg.model, pretrained=False).to(DEVICE)
        self.model.load_state_dict(torch.load(run_dir / "best.pt", map_location=DEVICE))
        self.model.eval()
        self.tf = build_transforms(self.cfg.aug, self.cfg.img_size, train=False)
        self.cam = GradCAM(self.model, DEVICE)

    @torch.no_grad()
    def _probs(self, tensor: torch.Tensor) -> np.ndarray:
        return torch.softmax(self.model(tensor.to(DEVICE)), dim=1)[0].cpu().numpy()

    def predict(self, pil_image: Image.Image):
        """返回 (Markdown 文字, 叠加 CAM 的图片, 各类别概率字典)。"""
        if pil_image is None:
            return "请先上传一张图片，或点击摄像头上传拍照按钮。", None, {}

        pil_image = pil_image.convert("RGB")
        tensor = self.tf(pil_image).unsqueeze(0)
        probs = self._probs(tensor)
        order = np.argsort(-probs)[:3]

        top1 = int(order[0])
        coarse = CLASS_TO_COARSE[CLASS_NAMES[top1]]
        color = CLASS_COLORS[coarse]

        rows = []
        for rank, idx in enumerate(order, start=1):
            rows.append(
                f"| {rank} | {CLASS_NAMES_ZH[CLASS_NAMES[idx]]} ({CLASS_NAMES[idx]}) "
                f"| {probs[idx]*100:.2f}% | {CLASS_TO_COARSE[CLASS_NAMES[idx]]} |"
            )
        md = (
            f"### 识别结果：<span style='color:{color}'>{coarse} · "
            f"{CLASS_NAMES_ZH[CLASS_NAMES[top1]]}</span>\n\n"
            f"细粒度类别：**{CLASS_NAMES[top1]}**，置信度 **{probs[top1]*100:.2f}%**\n\n"
            "| Top-K | 细粒度类别 | 置信度 | 生活垃圾分类大类 |\n"
            "| --- | --- | --- | --- |\n" + "\n".join(rows) + "\n"
        )

        cam = self.cam(tensor, class_idx=top1)[0]
        base = denormalize(tensor[0]).permute(1, 2, 0).numpy()
        overlay = overlay_cam(base, cam)

        # 模型置信度低时给出提示，避免"什么都敢答"
        if probs[top1] < 0.5:
            md += "\n> ⚠️ 最高置信度低于 50%，建议换一张光线更好、主体更清晰的照片。"

        prob_dict = {CLASS_NAMES_ZH[c]: float(probs[i]) for i, c in enumerate(CLASS_NAMES)}
        return md, overlay, prob_dict


def build_app(initial_run: str | None = None) -> gr.Blocks:
    runs = discover_runs()
    if not runs:
        raise SystemExit("runs/ 下没有可用模型，请先运行 src/train.py 完成训练。")

    # 默认选择测试准确率最高的实验，避免"默认用了个差模型"
    if initial_run:
        matched = [k for k in runs if k.startswith(initial_run)]
        default_label = matched[0] if matched else max(
            runs, key=lambda k: json.loads((runs[k] / "metrics.json").read_text(encoding="utf-8"))["test"]["macro_f1"]
        )
    else:
        default_label = max(
            runs, key=lambda k: json.loads((runs[k] / "metrics.json").read_text(encoding="utf-8"))["test"]["macro_f1"]
        )
    predictor = Predictor(runs[default_label])

    samples = sorted(
        [str(p) for p in (PROJECT_ROOT / "demo_samples").glob("*.jpg")]
    ) if (PROJECT_ROOT / "demo_samples").exists() else []

    with gr.Blocks(title="生活垃圾分类识别系统") as demo:
        gr.Markdown(
            "# ♻️ 生活垃圾分类识别系统\n"
            f"模型：`{predictor.cfg.run_name()}`　"
            f"测试集准确率：**{predictor.summary['test']['acc']*100:.2f}%**　"
            f"设备：`{DEVICE}`\n\n"
            "上传图片或直接拍照，模型会给出细粒度类别、置信度、生活垃圾分类大类，"
            "并用 Grad-CAM 高亮它判断时关注的区域（红色为高响应）。"
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(
                    label="输入图片（可上传，也可用摄像头拍照）",
                    sources=["upload", "webcam"],
                    type="pil",
                    height=320,
                )
                btn = gr.Button("开始识别", variant="primary")
                if samples:
                    gr.Examples(examples=samples[:6], inputs=inp, label="示例图片（测试集）")
            with gr.Column(scale=1):
                out_md = gr.Markdown("等待输入……")
                out_cam = gr.Image(label="Grad-CAM 关注区域", height=280)
                out_prob = gr.Label(label="各类别概率", num_top_classes=6)

        btn.click(predictor.predict, inputs=inp, outputs=[out_md, out_cam, out_prob])
        inp.change(predictor.predict, inputs=inp, outputs=[out_md, out_cam, out_prob])
        gr.Markdown(
            "> 说明：本模型输出 6 个细粒度类别，再按《城镇生活垃圾分类标志》映射到"
            "生活垃圾分类大类。TrashNet 数据集不包含厨余垃圾与有害垃圾样本，"
            "因此系统目前只输出「可回收物 / 其他垃圾」两类大类结果。"
        )
    return demo


def _relax_local_check() -> None:
    """Windows 上 gradio 4.x 的 localhost 自检（HEAD 请求）经常误报失败。

    实测服务本身能正常起来并响应 GET，这里把这个自检降级为总是通过，
    避免 launch() 直接抛 "When localhost is not accessible..."。
    """
    try:
        import gradio.networking as gnet

        gnet.url_ok = lambda url: True  # noqa: ARG005
    except Exception:  # pragma: no cover - 仅防御性处理
        pass

    # gradio 4.44 + pydantic v2 的已知缺陷：首页渲染时会调用 Blocks.get_api_info()，
    # 其中 gradio_client 的 JSON Schema 解析在遇到 additionalProperties 为布尔值时抛
    # TypeError: argument of type 'bool' is not iterable，导致首页 500。
    # 该接口只服务于「Use via API」面板，失败时返回空字典即可，不影响推理功能。
    try:
        import gradio.blocks as _gblocks

        _orig_get_api_info = _gblocks.Blocks.get_api_info

        def _safe_get_api_info(self, all_endpoints: bool = False):
            try:
                return _orig_get_api_info(self, all_endpoints)
            except Exception:  # pragma: no cover
                return {}

        _gblocks.Blocks.get_api_info = _safe_get_api_info
    except Exception:  # pragma: no cover
        pass


def main() -> None:
    p = argparse.ArgumentParser(description="垃圾分类识别 Demo")
    p.add_argument("--run", default=None, help="指定实验名，默认取准确率最高者")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="生成公网临时链接（需外网）")
    args = p.parse_args()

    _relax_local_check()
    app = build_app(args.run)
    app.launch(server_name="127.0.0.1", server_port=args.port, share=args.share, inbrowser=True)

if __name__ == "__main__":
    main()
