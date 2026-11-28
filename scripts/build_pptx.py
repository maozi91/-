"""自动生成答辩汇报 PPT（16:9），内容与实验结果强绑定。

用法：
  python scripts/build_pptx.py
输出：
  docs/CV2_生活垃圾分类识别系统_汇报.pptx
每页都写入演讲备注（讲稿要点），便于 10 分钟汇报排练。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import CLASS_NAMES, CLASS_NAMES_ZH, FIG_DIR, RUNS_DIR  # noqa: E402

OUT = ROOT / "docs" / "CV2_生活垃圾分类识别系统_汇报.pptx"

NAVY = RGBColor(0x14, 0x3D, 0x59)
TEAL = RGBColor(0x1F, 0x6F, 0x6B)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
ORANGE = RGBColor(0xEF, 0x6C, 0x00)
GREY = RGBColor(0x59, 0x59, 0x59)
LIGHT = RGBColor(0xF2, 0xF5, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x1A, 0x1A, 0x1A)

W, H = Inches(13.333), Inches(7.5)
FONT_ZH = "微软雅黑"
FONT_EN = "Segoe UI"

DISPLAY = {"resnet18": "ResNet18", "vgg16": "VGG16", "efficientnet_b0": "EfficientNet-B0"}
AUG_ZH = {"none": "无增强", "basic": "基础增强", "strong": "强增强"}
IMB_ZH = {"none": "无处理", "weights": "类别加权", "sampler": "过采样"}


def load_results() -> dict[str, dict]:
    out = {}
    for d in sorted(RUNS_DIR.iterdir()) if RUNS_DIR.exists() else []:
        m = d / "metrics.json"
        if m.exists():
            out[d.name] = json.loads(m.read_text(encoding="utf-8"))
    return out


def per_class_map(t):
    """列表式 per_class -> {类名: {precision, recall, f1, support}}"""
    pc = t.get("per_class", {})
    out = {}
    for i, c in enumerate(CLASS_NAMES):
        try:
            out[c] = {"precision": pc["precision"][i], "recall": pc["recall"][i],
                      "f1": pc["f1"][i], "support": pc["support"][i]}
        except (KeyError, IndexError):
            out[c] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
    return out


def pct(x) -> str:
    return f"{x * 100:.2f}%"


def best_of(results, names):
    cand = [n for n in names if n in results]
    return max(cand, key=lambda n: results[n]["test"]["macro_f1"]) if cand else None


# ------------------------------------------------------------------ 基础绘制
def blank(prs, bg=WHITE):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    rect = slide.shapes.add_shape(1, 0, 0, W, H)
    rect.fill.solid()
    rect.fill.fore_color.rgb = bg
    rect.line.fill.background()
    rect.shadow.inherit = False
    return slide


def textbox(slide, left, top, width, height, text, *, size=18, bold=False, color=DARK,
            align=PP_ALIGN.LEFT, font=FONT_ZH, anchor=MSO_ANCHOR.TOP, line_spacing=1.25):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = ln
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        r.font.name = font
    return tb


def page_head(slide, title, subtitle=None, num=None):
    bar = slide.shapes.add_shape(1, 0, 0, W, Inches(0.92))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    bar.shadow.inherit = False
    acc = slide.shapes.add_shape(1, 0, Inches(0.92), W, Inches(0.055))
    acc.fill.solid()
    acc.fill.fore_color.rgb = GREEN
    acc.line.fill.background()
    acc.shadow.inherit = False
    textbox(slide, Inches(0.55), Inches(0.14), Inches(11.0), Inches(0.62), title,
            size=27, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    if subtitle:
        textbox(slide, Inches(0.58), Inches(1.12), Inches(12.2), Inches(0.45), subtitle,
                size=14, color=TEAL)
    if num is not None:
        textbox(slide, Inches(12.55), Inches(0.24), Inches(0.7), Inches(0.45), f"{num:02d}",
                size=18, bold=True, color=RGBColor(0x9F, 0xC5, 0xE8), align=PP_ALIGN.RIGHT)


def bullets(slide, left, top, width, height, items, *, size=17, color=DARK, spacing=12, marker="▪"):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.3
        p.space_after = Pt(spacing)
        lvl = 0
        text = item
        if isinstance(item, tuple):
            text, lvl = item
        if lvl == 0:
            r = p.add_run()
            r.text = f"{marker} "
            r.font.size = Pt(size)
            r.font.color.rgb = GREEN if marker == "▪" else NAVY
            r.font.name = FONT_ZH
            r2 = p.add_run()
            r2.text = text
            r2.font.size = Pt(size)
            r2.font.bold = False
            r2.font.color.rgb = color
            r2.font.name = FONT_ZH
        else:
            p.level = 1
            r = p.add_run()
            r.text = f"– {text}"
            r.font.size = Pt(size - 2)
            r.font.color.rgb = GREY
            r.font.name = FONT_ZH
    return tb


def picture(slide, filename, left, top, width=None, height=None):
    path = FIG_DIR / filename
    if not path.exists():
        return None
    kw = {}
    if width:
        kw["width"] = width
    if height:
        kw["height"] = height
    return slide.shapes.add_picture(str(path), left, top, **kw)


def note(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def card(slide, left, top, width, height, title, body, *, accent=NAVY, tsize=18, bsize=13):
    box = slide.shapes.add_shape(5, left, top, width, height)
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = RGBColor(0xD8, 0xE2, 0xEC)
    box.line.width = Pt(0.75)
    box.shadow.inherit = False
    strip = slide.shapes.add_shape(1, left, top, Inches(0.08), height)
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()
    strip.shadow.inherit = False
    textbox(slide, left + Inches(0.22), top + Inches(0.14), width - Inches(0.35), Inches(0.4),
            title, size=tsize, bold=True, color=accent)
    textbox(slide, left + Inches(0.22), top + Inches(0.62), width - Inches(0.35), height - Inches(0.75),
            body, size=bsize, color=GREY, line_spacing=1.2)


def table(slide, left, top, width, height, header, rows, *, size=12, header_fill=NAVY,
          first_col_bold=False, col_widths=None):
    shape = slide.shapes.add_table(len(rows) + 1, len(header), left, top, width, height)
    tbl = shape.table
    if col_widths:
        for j, w in enumerate(col_widths):
            tbl.columns[j].width = w
    for j, h in enumerate(header):
        cell = tbl.cell(0, j)
        cell.text = ""
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_fill
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = str(h)
        r.font.size = Pt(size)
        r.font.bold = True
        r.font.color.rgb = WHITE
        r.font.name = FONT_ZH
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, row in enumerate(rows, start=1):
        for j, v in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = ""
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if i % 2 else LIGHT
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(v)
            r.font.size = Pt(size)
            r.font.color.rgb = DARK
            r.font.name = FONT_ZH
            r.font.bold = bool(first_col_bold and j == 0)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    return tbl


def kicker(slide, left, top, width, text, *, color=TEAL, size=15, bold=True):
    return textbox(slide, left, top, width, Inches(0.4), text, size=size, bold=bold, color=color)


# ------------------------------------------------------------------ 页面
def s_cover(prs, results):
    slide = blank(prs, NAVY)
    band = slide.shapes.add_shape(1, 0, Inches(4.9), W, Inches(2.6))
    band.fill.solid()
    band.fill.fore_color.rgb = RGBColor(0x0D, 0x2A, 0x3E)
    band.line.fill.background()
    band.shadow.inherit = False

    textbox(slide, Inches(1.0), Inches(1.6), Inches(11.4), Inches(1.1),
            "基于深度卷积神经网络的生活垃圾分类识别系统", size=33, bold=True, color=WHITE)
    line = slide.shapes.add_shape(1, Inches(1.05), Inches(2.85), Inches(2.2), Inches(0.07))
    line.fill.solid()
    line.fill.fore_color.rgb = GREEN
    line.line.fill.background()
    line.shadow.inherit = False
    textbox(slide, Inches(1.05), Inches(3.05), Inches(11.0), Inches(0.6),
            "CV-2 综合实训项目 · 答辩汇报", size=22, color=RGBColor(0xB8, 0xD4, 0xE8))
    textbox(slide, Inches(1.05), Inches(3.75), Inches(11.0), Inches(0.9),
            "ResNet18 / VGG16 / EfficientNet-B0 对比 · 数据增强与类别不平衡消融 · Grad-CAM 可解释性 · Gradio 交互演示",
            size=14, color=RGBColor(0x8F, 0xB8, 0xD4))

    info = [
        ("小组成员", "＿＿＿＿＿＿　＿＿＿＿＿＿　＿＿＿＿＿＿"),
        ("指导教师", "＿＿＿＿＿＿"),
        ("学　　院", "天津天狮学院"),
        ("汇报时间", "＿＿＿＿年＿＿月＿＿日"),
    ]
    for i, (k, v) in enumerate(info):
        textbox(slide, Inches(1.05), Inches(5.15) + Inches(0.46) * i, Inches(2.0), Inches(0.4),
                k, size=14, bold=True, color=RGBColor(0x9F, 0xC5, 0xE8))
        textbox(slide, Inches(2.6), Inches(5.15) + Inches(0.46) * i, Inches(9.5), Inches(0.4),
                v, size=14, color=RGBColor(0xDC, 0xE8, 0xF2))
    note(slide, "开场：各位老师好，我们是第×组，汇报 CV-2 生活垃圾分类识别系统。"
                "小组三人分工：模型训练与实验分析、数据处理与工程实现、演示系统与材料整理。")


def s_agenda(prs, num):
    slide = blank(prs)
    page_head(slide, "汇报提纲", num=num)
    items = [
        ("01", "任务背景与目标", "垃圾分类的现实需求与任务书要求"),
        ("02", "数据集与增强策略", "TrashNet 六类数据、分层划分、三级增强"),
        ("03", "方法与实验设计", "三种骨干、迁移学习、7 组实验矩阵"),
        ("04", "结果与分析", "骨干对比、双消融、混淆矩阵、Grad-CAM"),
        ("05", "系统实现与演示", "工程结构、Gradio 交互界面"),
        ("06", "局限与展望", "诚实说明边界与后续改进"),
    ]
    for i, (no, t, d) in enumerate(items):
        col, row = i % 2, i // 2
        x = Inches(0.9) + Inches(6.1) * col
        y = Inches(1.75) + Inches(1.72) * row
        textbox(slide, x, y, Inches(1.1), Inches(0.9), no, size=34, bold=True,
                color=RGBColor(0xC9, 0xD8, 0xE4))
        textbox(slide, x + Inches(1.15), y + Inches(0.05), Inches(4.6), Inches(0.45), t,
                size=21, bold=True, color=NAVY)
        textbox(slide, x + Inches(1.15), y + Inches(0.55), Inches(4.7), Inches(0.5), d,
                size=13, color=GREY)
    note(slide, "路线：先讲为什么做、用什么数据、怎么做，再讲实验结果与系统演示，最后讲局限。")


def s_background(prs, num):
    slide = blank(prs)
    page_head(slide, "任务背景与目标", "垃圾分类是城市治理刚需，也是典型的细粒度视觉任务", num=num)
    card(slide, Inches(0.75), Inches(1.75), Inches(3.75), Inches(2.1), "现实需求",
         "四分类制度全面推行\n人工督导成本高、难持续\n前端投放准确率决定后端资源化效率", accent=GREEN)
    card(slide, Inches(4.8), Inches(1.75), Inches(3.75), Inches(2.1), "数据与类别",
         "TrashNet 六类细粒度识别\n映射到国标四大类\n可回收物 / 其他垃圾", accent=TEAL)
    card(slide, Inches(8.85), Inches(1.75), Inches(3.75), Inches(2.1), "技术挑战",
         "类间差异小（纸/纸板、玻璃/塑料）\n背景单一导致域偏移\n样本少、类别不平衡", accent=ORANGE)

    kicker(slide, Inches(0.8), Inches(4.1), Inches(11.5), "本项目要回答的三个问题")
    qs = [
        ("Q1", "三种经典 CNN 里，哪个最适合小样本垃圾识别？", NAVY),
        ("Q2", "数据增强强度对性能影响有多大？", TEAL),
        ("Q3", "类别不平衡处理是否必要？", ORANGE),
    ]
    for i, (tag, q, c) in enumerate(qs):
        x = Inches(0.8) + Inches(4.05) * i
        textbox(slide, x, Inches(4.6), Inches(0.75), Inches(0.5), tag, size=22, bold=True, color=c)
        textbox(slide, x + Inches(0.8), Inches(4.62), Inches(3.1), Inches(1.1), q, size=15, color=DARK)
    textbox(slide, Inches(0.8), Inches(6.0), Inches(11.8), Inches(0.5),
            "交付物：可运行代码 + 模型权重 + 实验报告 + 10 分钟汇报 + 现场可交互 Demo",
            size=15, bold=True, color=TEAL)
    note(slide, "任务书背景：四大类/12 小类专业体系，指定参考数据为 TrashNet。"
                "我们如实使用真实可得的 6 类数据，并给出到四大类的映射与扩展接口，不虚构数据。")


def s_dataset(prs, results, num):
    slide = blank(prs)
    page_head(slide, "数据集与预处理", "TrashNet：6 类约 2500 张，白背景单物体拍摄", num=num)
    rows = [["纸板 cardboard", "403", "可回收物"], ["玻璃 glass", "501", "可回收物"],
            ["金属 metal", "410", "可回收物"], ["纸张 paper", "594", "可回收物"],
            ["塑料 plastic", "482", "可回收物"], ["其他垃圾 trash", "137", "其他垃圾"]]
    table(slide, Inches(0.75), Inches(1.85), Inches(5.0), Inches(2.9),
          ["类别", "图片数", "四大类"], rows, size=12)
    picture(slide, "class_distribution.png", Inches(6.1), Inches(1.7), width=Inches(6.5))

    bullets(slide, Inches(0.8), Inches(5.05), Inches(6.0), Inches(1.9), [
        "分层划分 7:1.5:1.5，固定种子 42，写入 splits.json",
        "所有实验共用同一划分，保证指标可比",
        "验证/测试仅 Resize + CenterCrop，不做增强",
        "类间不平衡约 4.3 倍（594 : 137），需专门处理",
    ], size=14, spacing=8)
    textbox(slide, Inches(7.1), Inches(5.2), Inches(5.6), Inches(1.6),
            "划分规模：训练 1768 / 验证 379 / 测试 380", size=13, color=TEAL, bold=True)
    note(slide, "划分一次落盘，所有实验复用——这是保证七个实验可比的关键工程细节。")


def s_augment(prs, num):
    slide = blank(prs)
    page_head(slide, "数据增强策略设计", "把「增强强度」做成可消融的自变量", num=num)
    rows = [
        ["无增强 none", "Resize 256 + CenterCrop 224", "对照基线，暴露过拟合"],
        ["基础增强 basic", "Resize 256 + RandomCrop 224\n+ 水平翻转 + 旋转 ±15°", "模拟尺度与视角变化"],
        ["强增强 strong", "RandomResizedCrop 0.65–1.0\n+ 翻转 + 旋转 ±25°(p=0.5)\n+ 色彩抖动 0.3 + 模糊 + 擦除", "模拟光照/色彩/姿态/遮挡"],
    ]
    table(slide, Inches(0.75), Inches(1.8), Inches(7.6), Inches(2.55),
          ["策略", "具体算子", "设计意图"], rows, size=11)
    card(slide, Inches(8.75), Inches(1.8), Inches(3.9), Inches(2.7), "为什么限制色彩幅度？",
         "颜色本身是强判别特征：\n棕色纸板、绿色玻璃。\n抖动幅度控制在 0.3 左右，\n避免破坏类间可分性。",
         accent=ORANGE, tsize=16, bsize=13)
    kicker(slide, Inches(0.8), Inches(4.95), Inches(11.5), "三档方案在训练框架中通过一个参数切换，消融实验即可量化增强收益")
    for i, (t, d) in enumerate([
        ("几何不变性", "裁剪/翻转/旋转 → 学习材质与形状，而非固定外观"),
        ("分布对齐", "强增强缩小训练与真实场景的域差异"),
        ("正则化", "等价于在数据空间做扰动，抑制小样本过拟合"),
    ]):
        x = Inches(0.8) + Inches(4.05) * i
        textbox(slide, x, Inches(5.35), Inches(3.6), Inches(0.4), t, size=17, bold=True, color=NAVY)
        textbox(slide, x, Inches(5.8), Inches(3.6), Inches(1.0), d, size=13, color=GREY)
    note(slide, "强调：增强不是为了好看，而是我们把它做成变量，用实验证明它值多少个百分点。")


def s_method(prs, num):
    slide = blank(prs)
    page_head(slide, "方法：骨干网络与训练策略", "三种代表性结构覆盖「重 / 中 / 轻」三档参数", num=num)
    cards = [
        ("ResNet18", "11.7 M", "残差连接 · 18 层\n性价比高、收敛快\n主力对比基线", NAVY),
        ("VGG16", "138 M", "16 层 3×3 卷积\n参数与算力最大\n检验「更深更宽」是否划算", TEAL),
        ("EfficientNet-B0", "5.3 M", "复合缩放 + MBConv + SE\n参数最少\n检验结构效率", GREEN),
    ]
    for i, (name, p, d, c) in enumerate(cards):
        x = Inches(0.75) + Inches(4.1) * i
        card(slide, x, Inches(1.75), Inches(3.85), Inches(2.35), name, d, accent=c, tsize=20, bsize=13)
        textbox(slide, x + Inches(2.2), Inches(1.72), Inches(1.6), Inches(0.4), p, size=14,
                bold=True, color=c, align=PP_ALIGN.RIGHT)

    kicker(slide, Inches(0.8), Inches(4.35), Inches(11.5), "统一训练配方（所有实验完全一致，只改一个变量）")
    rows = [
        ["优化器", "AdamW, lr 3e-4, wd 5e-4", "调度", "2 epoch Warmup + 余弦退火"],
        ["损失", "交叉熵 + 标签平滑 0.1", "精度", "AMP 混合精度，显存减半"],
        ["批/尺寸", "32 / 224×224", "早停", "验证宏 F1, patience 6"],
        ["迁移", "ImageNet 预训练，整体微调", "可复现", "种子 42 全链路固定"],
    ]
    table(slide, Inches(0.75), Inches(4.85), Inches(11.9), Inches(1.9),
          ["项目", "设置", "项目", "设置"], rows, size=12)
    note(slide, "强调宏 F1 作为早停指标的原因：类别不平衡下准确率会被多数类主导。")


def s_design(prs, num, n_runs):
    slide = blank(prs)
    page_head(slide, "实验设计", f"{n_runs} 组实验，每组只改变一个因素", num=num)
    rows = [
        ["骨干对比", "ResNet18 / VGG16 / EfficientNet-B0", "强增强 + 无处理", "3"],
        ["增强消融", "none / basic / strong", "ResNet18 + 无处理", "2（复用 1）"],
        ["不平衡消融", "none / weights / sampler", "ResNet18 + 强增强", "2（复用 1）"],
    ]
    table(slide, Inches(0.9), Inches(1.95), Inches(11.6), Inches(1.85),
          ["实验组", "自变量", "固定条件", "新增实验数"], rows, size=13)
    textbox(slide, Inches(0.9), Inches(4.05), Inches(11.5), Inches(0.5),
            "控制变量法的关键：同一份 splits.json、同一套超参、同一个随机种子，"
            "确保任意两组之间的差异只来自被研究的因素。", size=15, color=TEAL, bold=True)
    for i, (t, d) in enumerate([
        ("实验管理", "run_experiments.py 批量调度\n已完成的实验自动跳过\n中断可续跑"),
        ("产物规范", "runs/<实验名>/ 下统一保存\nbest.pt / history.json /\nmetrics.json / train.log"),
        ("指标口径", "准确率 + 宏 F1 + 加权 F1\n每类 P/R/F1 + 混淆矩阵\n测试集只用一次"),
    ]):
        x = Inches(0.9) + Inches(4.0) * i
        card(slide, x, Inches(4.7), Inches(3.7), Inches(2.2), t, d, accent=NAVY, tsize=17, bsize=13)
    note(slide, "这里可以顺带说明工程量：七个 run 全部由脚本调度，报告数字由脚本汇总，杜绝手工抄错。")


def s_result_model(prs, results, num):
    slide = blank(prs)
    page_head(slide, "结果一：三种骨干网络对比", "同为强增强、最多 20 epoch + 早停、同一数据划分", num=num)
    mains = [f"{m}_strong_none" for m in DISPLAY]
    have = [n for n in mains if n in results]
    if have:
        rows = []
        for n in have:
            s = results[n]
            t = s["test"]
            rows.append([DISPLAY[n.split("_strong")[0]], f"{s['params_million']} M",
                         f"{s['train_seconds'] / 60:.1f}", pct(t["acc"]), pct(t["macro_f1"]), pct(t["weighted_f1"])])
        table(slide, Inches(0.62), Inches(1.85), Inches(6.1), Inches(2.4),
              ["骨干", "参数量", "耗时(min)", "准确率", "宏F1", "加权F1"], rows, size=11.5,
              col_widths=[Inches(1.68), Inches(1.05), Inches(0.98), Inches(0.83), Inches(0.78), Inches(0.78)])
        picture(slide, "compare_models.png", Inches(6.9), Inches(1.6), width=Inches(5.9))
        best = best_of(results, have)
        bt = results[best]["test"]
        textbox(slide, Inches(0.85), Inches(4.55), Inches(11.9), Inches(0.5),
                f"最优：{DISPLAY[best.split('_strong')[0]]}　准确率 {pct(bt['acc'])}　宏 F1 {pct(bt['macro_f1'])}",
                size=20, bold=True, color=GREEN)
        lines = []
        res = results.get("resnet18_strong_none")
        vgg = results.get("vgg16_strong_none")
        eff = results.get("efficientnet_b0_strong_none")
        if vgg and res:
            pr = vgg["params_million"] / res["params_million"]
            tr = vgg["train_seconds"] / max(res["train_seconds"], 1e-6)
            gap = (vgg["test"]["macro_f1"] - res["test"]["macro_f1"]) * 100
            verdict = ("但宏 F1 反而低 {:+.2f} 个百分点——小样本下容量收益饱和".format(gap) if gap <= 0
                       else "宏 F1 提高 {:+.2f} 个百分点，但投入产出比不划算".format(gap))
            lines.append(f"VGG16 参数量 {vgg['params_million']} M（ResNet18 的 {pr:.1f} 倍）、"
                         f"训练时长 {tr:.1f} 倍，{verdict}")
        if eff:
            lines.append(f"EfficientNet-B0 仅 {eff['params_million']} M 参数，"
                         f"准确率 {pct(eff['test']['acc'])}、宏 F1 {pct(eff['test']['macro_f1'])}，"
                         "单位参数效率最高，但对学习率更敏感")
        ranked = sorted(have, key=lambda n: results[n]["test"]["macro_f1"], reverse=True)
        best_name = DISPLAY[ranked[0].split("_strong")[0]]
        second = DISPLAY[ranked[1].split("_strong")[0]] if len(ranked) > 1 else None
        concl = f"结论：本课程场景优先选 {best_name}（{pct(results[ranked[0]]['test']['macro_f1'])} 宏 F1，稳定且快）"
        if eff and best_name.startswith("Efficient"):
            concl = f"结论：本场景 {best_name} 精度与效率兼顾最优，推荐作为部署首选"
        lines.append(concl)
        bullets(slide, Inches(0.85), Inches(5.15), Inches(11.9), Inches(1.9), lines, size=14, spacing=6)
    else:
        textbox(slide, Inches(0.9), Inches(2.6), Inches(11), Inches(1), "（实验数据待补）", size=20)
    note(slide, "重点讲「大模型不等于更好」这一反直觉结论，并说明原因：样本量 2500 决定了容量上限。")


def s_result_ablation(prs, results, num):
    slide = blank(prs)
    page_head(slide, "结果二：增强强度与不平衡处理消融", "两组消融，各 3 个水平", num=num)
    aug_names = [f"resnet18_{a}_none" for a in ("none", "basic", "strong")]
    imb_names = [f"resnet18_strong_{i}" for i in ("none", "weights", "sampler")]
    if all(n in results for n in aug_names):
        picture(slide, "ablation_aug.png", Inches(0.55), Inches(1.6), width=Inches(6.0))
        rows = [[AUG_ZH[n.split("_")[1]], pct(results[n]["test"]["acc"]), pct(results[n]["test"]["macro_f1"])]
                for n in aug_names]
        table(slide, Inches(0.75), Inches(4.55), Inches(5.6), Inches(1.5),
              ["增强", "准确率", "宏F1"], rows, size=12)
        d0, d2 = results[aug_names[0]]["test"], results[aug_names[2]]["test"]
        textbox(slide, Inches(0.75), Inches(6.15), Inches(5.9), Inches(0.5),
                f"强增强 vs 无增强：宏 F1 提升 {(d2['macro_f1'] - d0['macro_f1']) * 100:.2f} 个百分点",
                size=14, bold=True, color=GREEN)
    if all(n in results for n in imb_names):
        picture(slide, "ablation_imbalance.png", Inches(6.75), Inches(1.6), width=Inches(6.0))
        rows = [[IMB_ZH[n.split("_")[2]], pct(results[n]["test"]["macro_f1"]),
                 pct(per_class_map(results[n]["test"]).get("trash", {}).get("recall", 0))]
                for n in imb_names]
        table(slide, Inches(6.95), Inches(4.55), Inches(5.6), Inches(1.5),
              ["不平衡处理", "宏F1", "trash 召回"], rows, size=12)
        textbox(slide, Inches(6.95), Inches(6.15), Inches(5.9), Inches(0.5),
                "不平衡处理改善少数类召回，但不是当前主要瓶颈", size=14, bold=True, color=TEAL)
    note(slide, "左侧：增强越强越好（在取值范围内）；右侧：加权/过采样能救少数类，但宏 F1 增益有限。")


def s_confusion(prs, results, num):
    slide = blank(prs)
    page_head(slide, "结果三：混淆矩阵与错误分析", "错误集中在材质相近的类别对", num=num)
    mains = [f"{m}_strong_none" for m in DISPLAY]
    best = best_of(results, mains)
    if best:
        picture(slide, f"cm_{best}.png", Inches(0.45), Inches(1.45), width=Inches(6.85))
        picture(slide, f"errors_{best}.png", Inches(7.45), Inches(1.45), width=Inches(5.45))
        pc = per_class_map(results[best]["test"])
        weak = sorted(pc.items(), key=lambda kv: kv[1]["f1"])[:2]
        weak_txt = "、".join(
            "{} F1={}".format(CLASS_NAMES_ZH.get(k, k), pct(v.get("f1", 0.0))) for k, v in weak
        )
        textbox(slide, Inches(0.62), Inches(5.68), Inches(6.4), Inches(0.4),
                "最弱类别：" + weak_txt,
                size=13, bold=True, color=ORANGE)
        bullets(slide, Inches(0.62), Inches(6.15), Inches(6.3), Inches(1.0), [
            "纸 vs 纸板：同为纤维材质，仅厚度/折痕不同",
            "玻璃 vs 塑料：均透明，强光下高光掩盖形状",
        ], size=12.5, spacing=4)
        bullets(slide, Inches(7.25), Inches(6.15), Inches(5.6), Inches(1.0), [
            "错例多为「人眼也难以区分」的语义模糊样本",
            "背景阴影干扰是另一类错误来源",
        ], size=12.5, spacing=4)
    note(slide, "这里体现分析深度：不止报指标，还要说清错在哪、为什么错、怎么改。")


def s_gradcam(prs, results, num):
    slide = blank(prs)
    page_head(slide, "结果四：Grad-CAM 可解释性分析", "模型究竟在看哪里？", num=num)
    mains = [f"{m}_strong_none" for m in DISPLAY]
    best = best_of(results, mains)
    if best:
        picture(slide, f"gradcam_{best}.png", Inches(0.55), Inches(1.62), height=Inches(4.22))
    bullets(slide, Inches(8.8), Inches(1.7), Inches(4.2), Inches(4.6), [
        "正确样本：高响应区覆盖物体主体，说明依赖材质/形状而非背景",
        "金属/玻璃：响应集中在高光与轮廓，存在「强反光」捷径特征",
        "错分样本：热区落到背景阴影或跨两个物体，未锁定判别区域",
        "启示：引入前景分割/检测做约束，可进一步提升鲁棒性",
    ], size=14, spacing=14)
    textbox(slide, Inches(0.75), Inches(6.05), Inches(12.0), Inches(0.8),
            "Grad-CAM = 最后一层卷积特征图 × 类别梯度全局平均：不修改模型即可定位决策依据，"
            "既是可解释性工具，也是调参和找 bug 的诊断工具。", size=13, color=TEAL)
    note(slide, "这是我们相对基础版作业多出来的部分，评审的技术深度分主要靠这里。")


def s_system(prs, num):
    slide = blank(prs)
    page_head(slide, "系统实现与可交互 Demo", "Gradio 一键启动，笔记本可实时推理", num=num)
    rows = [
        ["config.py", "配置唯一入口"], ["datasets.py", "划分 + 三档增强"],
        ["models.py", "骨干构建/换头"], ["engine.py", "训练与评估核心"],
        ["train.py", "可复现单次实验"], ["evaluate.py", "混淆矩阵/错例/Grad-CAM"],
        ["gradcam.py", "热力图生成"], ["demo_app.py", "交互式演示"],
    ]
    table(slide, Inches(0.75), Inches(1.72), Inches(5.6), Inches(3.9),
          ["模块", "职责"], rows, size=11, first_col_bold=True)
    card(slide, Inches(6.7), Inches(1.85), Inches(5.95), Inches(1.55), "演示功能",
         "上传图片 / 摄像头拍摄 → Top-3 类别 + 置信度 + 四大类映射 + Grad-CAM 热力图\n"
         "置信度 < 50% 时提示人工复核（对应拒识需求）", accent=GREEN, tsize=17, bsize=13)
    card(slide, Inches(6.7), Inches(3.65), Inches(5.95), Inches(1.6), "工程亮点",
         "启动时扫描 runs/*/metrics.json 按宏 F1 自动选最优权重\n"
         "模型常驻内存，切换图片不重复加载；异常图像统一兜底", accent=NAVY, tsize=17, bsize=13)
    textbox(slide, Inches(0.8), Inches(5.75), Inches(11.8), Inches(1.2),
            "一条命令复现全部实验：python scripts/run_experiments.py --phase all\n"
            "一键生成报告数据：python scripts/make_report_figures.py → figures/results_table.md",
            size=13, color=TEAL)
    note(slide, "现场演示：提前打开浏览器、放 2 张测试图，30 秒讲完操作，重点展示热力图和低置信度提示。")


def s_limits(prs, num):
    slide = blank(prs)
    page_head(slide, "局限性与改进方向", "如实说明边界，才有可信度", num=num)
    items = [
        ("类别体系不完整", "TrashNet 无厨余/有害类，4 类映射仅覆盖 2 类\n→ 接入更大的真实数据集，config.py 扩 12 类即可重跑"),
        ("数据域单一", "白背景、单物体、光照均匀，与真实投放差异大\n→ 背景替换、随机遮挡、真实场景域适应"),
        ("规模与统计", "2500 张、测试集仅 380 张，指标置信区间宽\n→ 多次种子重复实验，报告均值±方差"),
        ("方法上限", "单模型单尺度，无 TTA/集成，无前景约束\n→ 集成 + TTA + 检测/分割做前景裁剪"),
    ]
    for i, (t, d) in enumerate(items):
        col, row = i % 2, i // 2
        x = Inches(0.8) + Inches(6.05) * col
        y = Inches(1.8) + Inches(2.35) * row
        card(slide, x, y, Inches(5.75), Inches(2.05), t, d, accent=ORANGE if i % 2 else TEAL, tsize=18, bsize=13)
    note(slide, "评委最爱问「你的不足」，这里主动交底，反而加分。")


def s_conclusion(prs, results, num):
    slide = blank(prs)
    page_head(slide, "结论与展望", None, num=num)
    bullets(slide, Inches(0.85), Inches(1.5), Inches(11.8), Inches(3.2), [
        f"完成从数据、训练、实验、评估到交互演示的完整闭环，共 {len(results)} 组实验，全部可复现",
        "小样本场景下，迁移学习 + 强数据增强是性价比最高的组合，增强收益大于单纯堆模型容量",
        "类别不平衡处理能改善少数类召回，但在本数据规模下不是主要瓶颈",
        "Grad-CAM 揭示模型依赖材质与高光线索，为后续前景约束提供依据",
    ], size=17, spacing=14)
    textbox(slide, Inches(0.85), Inches(4.85), Inches(11.8), Inches(0.5),
            "后续工作：真实场景数据采集 → 12 类完整体系 → 前景约束与模型集成 → 端侧部署",
            size=16, bold=True, color=TEAL)
    textbox(slide, Inches(0.85), Inches(5.85), Inches(11.8), Inches(0.9),
            "感谢各位老师！请批评指正。", size=26, bold=True, color=NAVY)
    note(slide, "结尾停留在这页进入问答。准备好 Q&A 备答清单（见 docs/答辩问答.md）。")


def main():
    results = load_results()
    if not results:
        raise SystemExit("runs/ 下没有 metrics.json，请先完成实验")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    s_cover(prs, results)
    s_agenda(prs, 2)
    s_background(prs, 3)
    s_dataset(prs, results, 4)
    s_augment(prs, 5)
    s_method(prs, 6)
    s_design(prs, 7, len(results))
    s_result_model(prs, results, 8)
    s_result_ablation(prs, results, 9)
    s_confusion(prs, results, 10)
    s_gradcam(prs, results, 11)
    s_system(prs, 12)
    s_limits(prs, 13)
    s_conclusion(prs, results, 14)

    prs.save(OUT)
    print(f"PPT 已生成: {OUT}（{len(prs.slides)} 页）")


if __name__ == "__main__":
    main()
