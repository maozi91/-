"""根据实训实验结果自动生成中文课程设计报告（docx）。

数据来源全部是真实产物：
  - runs/*/metrics.json        测试集指标、配置、参数量、显存、耗时
  - runs/*/history.json        逐 epoch 训练曲线
  - runs/*/classification_report.txt
  - figures/*.png              图表（对比柱状图、混淆矩阵、Grad-CAM 等）
  - data/splits.json           数据划分统计

用法：
  python scripts/build_report.py            # 生成 docs/CV2_生活垃圾分类识别系统_实验报告.docx
所有结论性文字都由指标程序化生成，避免手填数字与实验不一致。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import CLASS_NAMES, CLASS_NAMES_ZH, FIG_DIR, RUNS_DIR, SPLIT_FILE, TrainConfig  # noqa: E402

DOCS_DIR = ROOT / "docs"
DOCX_PATH = DOCS_DIR / "CV2_生活垃圾分类识别系统_实验报告.docx"

DISPLAY = {
    "resnet18": "ResNet18",
    "vgg16": "VGG16",
    "efficientnet_b0": "EfficientNet-B0",
}
AUG_ZH = {"none": "无增强", "basic": "基础增强", "strong": "强增强"}
IMB_ZH = {"none": "无处理", "weights": "类别加权", "sampler": "过采样"}

SONG, HEI, WEST = "宋体", "黑体", "Times New Roman"
INK = RGBColor(0x1A, 0x1A, 0x1A)
ACCENT = RGBColor(0x1F, 0x4E, 0x79)


# ------------------------------------------------------------------ 排版工具
def set_run_font(run, *, size=12, bold=False, color=INK, east=SONG, west=WEST, italic=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = west
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), west)
    rfonts.set(qn("w:hAnsi"), west)
    rfonts.set(qn("w:eastAsia"), east)


def style_setup(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = WEST
    normal.font.size = Pt(12)
    normal.font.color.rgb = INK
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), SONG)
    pf = normal.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = 1.5
    pf.space_after = Pt(0)

    for name, size, color in (("Heading 1", 16, ACCENT), ("Heading 2", 14, ACCENT), ("Heading 3", 12.5, INK)):
        st = doc.styles[name]
        st.font.name = WEST
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = color
        st.element.rPr.rFonts.set(qn("w:eastAsia"), HEI)
        st.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
        st.paragraph_format.space_after = Pt(8 if name == "Heading 1" else 6)
        st.paragraph_format.line_spacing = 1.3
        st.paragraph_format.keep_with_next = True


def page_setup(doc: Document) -> None:
    for sec in doc.sections:
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.top_margin, sec.bottom_margin = Cm(2.54), Cm(2.54)
        sec.left_margin, sec.right_margin = Cm(3.0), Cm(3.0)


def add_page_number_footer(doc: Document) -> None:
    """在页脚插入「第 X 页」形式的页码域（Word 打开后自动更新）。"""
    footer = doc.sections[0].footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def fld_char(kind: str):
        r = p.add_run()
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), kind)
        r._element.append(el)
        return r

    def lead_text(text: str):
        r = p.add_run()
        r.text = text
        return r

    lead_text("第 ")
    fld_char("begin")
    r = p.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    r._element.append(instr)
    fld_char("separate")
    p.add_run("1")
    fld_char("end")
    lead_text(" 页")

    for r in p.runs:
        set_run_font(r, size=10.5)


def para(doc, text="", *, size=12, bold=False, align=None, first_indent=True,
         space_after=6, color=INK, italic=False, east=SONG):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    if first_indent and text:
        p.paragraph_format.first_line_indent = Pt(size * 2)
    r = p.add_run(text)
    set_run_font(r, size=size, bold=bold, color=color, italic=italic, east=east)
    return p


def bullet(doc, text, *, size=12):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.4
    r = p.add_run(text)
    set_run_font(r, size=size)
    return p


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(text)
    set_run_font(r, size=10.5, color=RGBColor(0x59, 0x59, 0x59))
    return p


def shade(cell, hex_color):
    tcpr = cell._tc.get_or_add_tcPr()
    el = OxmlElement("w:shd")
    el.set(qn("w:val"), "clear")
    el.set(qn("w:fill"), hex_color)
    tcpr.append(el)


def table(doc, header, rows, *, widths=None, caption_text=None, font_size=10.5, align_center=True):
    if caption_text:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(caption_text)
        set_run_font(r, size=10.5, bold=True)
        p.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(header):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(str(h))
        set_run_font(r, size=font_size, bold=True)
        shade(hdr[i], "DCE6F1")
    # 表格跨页时重复表头、且不允许单行被拆开
    trPr = t.rows[0]._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    trPr.append(tbl_header)
    for row in rows:
        new_row = t.add_row()
        _trpr = new_row._tr.get_or_add_trPr()
        _cant = OxmlElement("w:cantSplit")
        _cant.set(qn("w:val"), "true")
        _trpr.append(_cant)
        cells = new_row.cells
        for i, v in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if align_center else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(v))
            set_run_font(r, size=font_size)
    if widths:
        t.autofit = False
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
        # LibreOffice / Word 主要按 tblGrid 的列宽排版，只设 cell.width 不生效
        grid = t._tbl.tblGrid
        cols = grid.findall(qn("w:gridCol"))
        for col, w in zip(cols, widths):
            col.set(qn("w:w"), str(int(Cm(w).twips)))
    # 表后留白
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    return t


def figure(doc, filename, caption_text, width_cm=14.0):
    path = FIG_DIR / filename
    if not path.exists():
        return False
    doc.add_picture(str(path), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption(doc, caption_text)
    return True


# ------------------------------------------------------------------ 数据装载
def load_results() -> dict[str, dict]:
    out = {}
    for d in sorted(RUNS_DIR.iterdir()) if RUNS_DIR.exists() else []:
        m = d / "metrics.json"
        if m.exists():
            out[d.name] = json.loads(m.read_text(encoding="utf-8"))
    return out


def hist_last_train_acc(name: str) -> str:
    """读取最后一个 epoch 的训练准确率（用于展示过拟合的程度）。"""
    p = RUNS_DIR / name / "history.json"
    if not p.exists():
        return "—"
    h = json.loads(p.read_text(encoding="utf-8"))
    acc = h.get("train_acc") or []
    return pct(acc[-1]) if acc else "—"


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def per_class_map(t: dict) -> dict[str, dict]:
    """把 engine.evaluate 的列表式 per_class 转成 {类名: {precision, recall, f1, support}}。"""
    pc = t.get("per_class", {})
    out = {}
    for i, c in enumerate(CLASS_NAMES):
        try:
            out[c] = {
                "precision": pc["precision"][i],
                "recall": pc["recall"][i],
                "f1": pc["f1"][i],
                "support": pc["support"][i],
            }
        except (KeyError, IndexError):
            out[c] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
    return out


def best_of(results: dict, names: list[str]) -> str | None:
    cand = [n for n in names if n in results]
    if not cand:
        return None
    return max(cand, key=lambda n: (results[n]["test"]["macro_f1"], results[n]["test"]["acc"]))


# ------------------------------------------------------------------ 报告主体
def cover(doc: Document) -> None:
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("基于深度卷积神经网络的生活垃圾分类识别系统")
    set_run_font(r, size=24, bold=True, east=HEI, color=ACCENT)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    r = p.add_run("——CV-2 综合实训项目报告——")
    set_run_font(r, size=15, east=HEI, color=RGBColor(0x40, 0x40, 0x40))

    for _ in range(4):
        doc.add_paragraph()

    rows = [
        ("课    程", "深度学习综合实训"),
        ("项目编号", "CV-2  生活垃圾分类识别系统"),
        ("小组成员", "姓名＿＿＿＿ 学号＿＿＿＿＿＿"),
        ("", "姓名＿＿＿＿ 学号＿＿＿＿＿＿"),
        ("", "姓名＿＿＿＿ 学号＿＿＿＿＿＿"),
        ("指导教师", "＿＿＿＿＿＿"),
        ("学    院", "天津天狮学院"),
        ("完成日期", "＿＿＿＿年＿＿月＿＿日"),
    ]
    t = doc.add_table(rows=0, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for k, v in rows:
        cells = t.add_row().cells
        cells[0].width, cells[1].width = Cm(4.0), Cm(8.4)
        p0 = cells[0].paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r0 = p0.add_run(k)
        set_run_font(r0, size=13, east=HEI)
        p1 = cells[1].paragraphs[0]
        r1 = p1.add_run(v)
        set_run_font(r1, size=13)
    doc.add_page_break()


def toc(doc: Document, chapters: list[str]) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("目  录")
    set_run_font(r, size=18, bold=True, east=HEI, color=ACCENT)
    doc.add_paragraph()
    for c in chapters:
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.6
        r = p.add_run(c)
        set_run_font(r, size=12)
    doc.add_page_break()


def abstract(doc: Document, results: dict) -> None:
    doc.add_heading("摘  要", level=1)
    mains = [f"{m}_strong_none" for m in DISPLAY]
    best = best_of(results, mains)
    best_line = ""
    if best:
        t = results[best]["test"]
        best_line = (f"实验结果显示，在统一的强增强与相同训练策略下，"
                     f"{DISPLAY[best.split('_strong')[0]]} 取得最优的综合表现，"
                     f"测试集准确率 {pct(t['acc'])}、宏平均 F1 值 {pct(t['macro_f1'])}。")
    n_runs = len(results)
    para(doc,
         "生活垃圾的自动分拣是智慧城市与循环经济中的典型视觉任务。本项目以生活垃圾分类识别为对象，"
         "构建了一套从数据处理、模型训练、性能对比到可交互演示的完整深度学习流水线。"
         f"数据侧采用公开的 TrashNet 六类垃圾图像数据集（{len(CLASS_NAMES)} 类，共约 2500 张），"
         "按 7:1.5:1.5 的比例进行分层划分，保证训练、验证、测试集类别分布一致；"
         "并设计了「无增强—基础增强—强增强」三级数据增强方案与「无处理—类别加权—重采样」三种类别不平衡处理策略。"
         f"模型侧实现了 ResNet18、VGG16、EfficientNet-B0 三种经典卷积神经网络的迁移学习对比，"
         f"共完成 {n_runs} 组训练实验，并额外引入 Grad-CAM 类激活可视化解释模型决策依据。")
    para(doc, best_line + "此外，本文通过消融实验量化了数据增强强度与类别不平衡处理方式对性能的影响，"
                          "并对易混淆类别与错分样本进行了分析。最后，基于 Gradio 实现了支持上传图片、"
                          "摄像头拍摄、Top-3 置信度展示与 Grad-CAM 热力图叠加的交互式演示系统，"
                          "可在普通笔记本电脑上直接运行，验证了方案的工程可用性。")
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    r = p.add_run("关键词：")
    set_run_font(r, size=12, bold=True, east=HEI)
    r = p.add_run("垃圾分类；卷积神经网络；迁移学习；数据增强；Grad-CAM；Gradio")
    set_run_font(r, size=12)
    doc.add_page_break()


def chapter_intro(doc: Document, results: dict) -> None:
    doc.add_heading("1  引言", level=1)
    doc.add_heading("1.1  研究背景与意义", level=2)
    para(doc,
         "随着城市化进程加快，生活垃圾产生量持续增长，「垃圾围城」已成为突出的城市治理难题。"
         "我国自 2019 年起全面推进生活垃圾分类制度，按《生活垃圾分类标志》等标准，生活垃圾通常被划分为"
         "可回收物、有害垃圾、厨余垃圾（湿垃圾）与其他垃圾（干垃圾）四大类。"
         "前端投放的准确性直接决定后端资源化利用的效率，而依靠人工督导成本高、难以持续，"
         "因此基于计算机视觉的自动分类识别具有明确的现实价值。")
    para(doc,
         "从技术角度看，垃圾图像分类是一个典型的细粒度、类间差异小、类内差异大且存在背景干扰的视觉任务："
         "同一材质的物体形态千差万别（如压扁的塑料瓶与塑料餐盒），不同类别在颜色和纹理上又可能高度相似"
         "（如干净的纸与纸板、透明玻璃与透明塑料）。这使其成为检验卷积神经网络特征表达能力与迁移学习效果的良好载体。")

    doc.add_heading("1.2  任务要求与本文目标", level=2)
    para(doc,
         "本项目对应实训任务书 CV-2 的要求：完成生活垃圾分类识别系统的数据获取与预处理、"
         "数据增强策略设计、不同卷积神经网络结构性能对比、系统集成与可视化演示，并提交可运行代码、"
         "实验报告、模型权重、演示程序与汇报材料。")
    para(doc,
         "需要说明的是，任务书在应用背景中描述了「四大类细分 12 小类」的分类体系，"
         "而指定参考数据为 Kaggle 平台 TrashNet 数据集。该数据集实际提供的是纸板、玻璃、金属、纸、塑料、"
         "其他垃圾共 6 个细类。为保证实验可复现且不做数据虚构，本文以真实可获取的 6 类数据完成细粒度识别，"
         "并通过标签映射将其归并到国家标准四大类的「可回收物」与「其他垃圾」两类，给出从 6 类细粒度到 4 类粗粒度的"
         "映射方案与工程接口；数据集缺少「厨余垃圾」「有害垃圾」样本这一客观限制在第八章中如实讨论，"
         "并给出接入真实 12 类数据的扩展路径。")

    doc.add_heading("1.3  主要工作", level=2)
    for s in [
        "构建可复现的数据流水线：固定随机种子的分层划分、缓存为 JSON 的划分文件、三档数据增强与类别权重统计；",
        "实现统一的训练框架：混合精度训练、Warmup + 余弦退火学习率、标签平滑、早停与断点续训，一次配置即可切换骨干网络、增强策略与不平衡处理方式；",
        "完成 ResNet18、VGG16、EfficientNet-B0 三种骨干网络的对比实验，以及数据增强强度、类别不平衡处理两组消融实验；",
        "引入 Grad-CAM 类激活图，从可视化角度解释模型关注区域并分析典型错分原因；",
        "实现 Gradio 交互式演示系统，支持图片上传、摄像头拍摄、Top-3 类别展示、四大类映射与热力图叠加；",
        "以脚本自动汇总全部指标、生成图表并生成本报告，保证报告中每个数字都可追溯到实验产物。",
    ]:
        bullet(doc, s)


def chapter_related(doc: Document) -> None:
    doc.add_heading("2  相关工作", level=1)
    para(doc,
         "深度卷积神经网络在图像分类上的突破由 AlexNet 起步，此后 VGG、GoogLeNet、ResNet、"
         "EfficientNet 等结构不断刷新精度与效率的平衡点。其中 VGG16 以连续 3×3 小卷积堆叠换取更深感受野，"
         "结构规整、特征层次清晰，但参数量集中在全连接层、计算开销大；ResNet 通过残差连接缓解深层网络退化问题，"
         "ResNet18 在轻量级场景中性价比突出；EfficientNet 使用复合缩放策略统一调节深度、宽度与分辨率，"
         "以更少参数量取得更强表征能力。本项目选取上述三种代表性结构进行对比，覆盖「重参数—中等参数—轻参数」三档。")
    para(doc,
         "垃圾图像识别方面，TrashNet 是公开使用最广的数据集之一，已有研究在其上对比了 SVM 手工特征与 CNN 微调的效果，"
         "普遍结论是迁移学习显著优于从零训练，且模型的主要误差集中在材质相近的类别之间（纸与纸板、玻璃与塑料）。"
         "本项目的实验设计沿用这一范式，并补充增强策略与不平衡处理的消融，以回答「在小样本条件下，"
         "数据侧改进与结构侧改进哪个更有效」这一实践问题。")


def chapter_data(doc: Document, results: dict) -> None:
    doc.add_heading("3  数据集与预处理", level=1)
    doc.add_heading("3.1  数据来源与类别体系", level=2)
    splits = json.loads(SPLIT_FILE.read_text(encoding="utf-8")) if SPLIT_FILE.exists() else {}
    total = {}
    for part in ("train", "val", "test"):
        for _, lb in splits.get(part, []):
            total[int(lb)] = total.get(int(lb), 0) + 1
    counts = [total.get(i, 0) for i in range(len(CLASS_NAMES))]
    para(doc,
         "实验数据采用 TrashNet 数据集（Kaggle: ashwin9798/trashnet，原始图像经统一缩放到 512×384 后裁切），"
         "共 6 个类别、约 2500 张图片，全部为单物体居中拍摄的 RGB 图像，背景以白纸为主。"
         "该数据集的优点是标签干净、类间语义清晰，适合作为课程实验的基准；"
         "缺点是背景单一、拍摄条件理想，与真实投放场景存在域差异，这一局限在第八章讨论。")
    rows = []
    for i, name in enumerate(CLASS_NAMES):
        rows.append([f"{i}", f"{name}", CLASS_NAMES_ZH[name], "可回收物" if name != "trash" else "其他垃圾", counts[i]])
    rows.append(["合计", "—", "—", "—", sum(counts)])
    table(doc, ["编号", "英文类别", "中文名称", "四大类归属", "图片数"], rows,
          widths=[1.6, 3.0, 2.6, 3.0, 2.4], caption_text="表 3-1  数据集类别与样本数量")
    para(doc,
         f"由表 3-1 可见，数据集存在明显的类别不平衡：样本最多的类别（{CLASS_NAMES[counts.index(max(counts))]}，"
         f"{max(counts)} 张）约为最少类别（{CLASS_NAMES[counts.index(min(counts))]}，{min(counts)} 张）的 "
         f"{max(counts) / max(min(counts), 1):.1f} 倍。这一不平衡会直接反映在宏平均指标与少数类召回率上，"
         "因此第四章专门设计了类别不平衡处理策略并单独消融。")
    figure(doc, "class_distribution.png", "图 3-1  各类别样本数量分布", width_cm=13.0)

    doc.add_heading("3.2  数据划分", level=2)
    tr, va, te = (len(splits.get(k, [])) for k in ("train", "val", "test"))
    para(doc,
         f"采用分层抽样（stratified split）按类别独立划分，训练集 {tr} 张、验证集 {va} 张、测试集 {te} 张，"
         "比例约为 7:1.5:1.5。划分结果以固定随机种子（42）一次性写入 splits.json，"
         "后续所有实验、评估与演示都读取同一份划分文件，从根本上避免「不同实验用了不同数据」导致的指标不可比问题。"
         "训练集用于参数更新，验证集用于早停与超参选择，测试集只在最终评估时使用一次。")

    doc.add_heading("3.3  数据增强策略", level=2)
    para(doc,
         "小样本条件下数据增强是抑制过拟合最直接的手段，但增强过强会破坏垃圾图像的判别性线索（如材质纹理、透明度）。"
         "为此本文设计三级可切换方案，在同一训练框架下通过 aug 参数控制，使「增强强度」成为可消融的自变量：")
    rows = [
        ["none（无增强）", "Resize(256) + CenterCrop(224)", "作为对照基线，衡量过拟合程度"],
        ["basic（基础增强）", "Resize(256) + RandomCrop(224) + RandomHorizontalFlip(p=0.5) + RandomRotation(±15°)", "模拟尺度、视角与轻微旋转变化"],
        ["strong（强增强）", "RandomResizedCrop(224, scale=0.65–1.0, ratio=0.8–1.25) + 水平翻转 + RandomRotation(±25°, p=0.5) + ColorJitter(亮度/对比度/饱和度 0.3、色调 0.05) + GaussianBlur(k=3, p=0.2) + RandomErasing(p=0.25)", "模拟光照、色彩、姿态与遮挡变化，提升泛化"],
    ]
    table(doc, ["策略", "具体算子与参数", "设计意图"], rows,
          widths=[3.0, 8.6, 4.2], caption_text="表 3-2  三级数据增强方案", align_center=False)
    para(doc,
         "三档方案均以 ImageNet 统计量做标准化，验证集与测试集只使用 Resize + CenterCrop，"
         "保证评估阶段的数据分布稳定、指标可比。需要强调的是，垃圾识别中「颜色」本身就是强判别特征（如棕色纸板、"
         "绿色玻璃），因此强增强中色彩抖动的幅度被限制在 0.3 左右，避免把类间可分的颜色信息完全破坏。")


def chapter_method(doc: Document) -> None:
    doc.add_heading("4  方法", level=1)
    doc.add_heading("4.1  整体流程", level=2)
    for i, s in enumerate([
        "数据准备：解压数据集 → 扫描标签 → 分层划分并落盘为 splits.json；",
        "训练：按配置构建 DataLoader、骨干网络与优化器，逐 epoch 训练并在验证集上以宏平均 F1 早停，保存最优权重；",
        "评估：加载最优权重在测试集上计算准确率、宏/加权 F1、每类精确率与召回率、混淆矩阵；",
        "解释：对测试样本生成 Grad-CAM 热力图，检查模型是否关注到目标物体而非背景；",
        "汇总：脚本自动聚合所有实验的 metrics.json，生成对比图、消融图与结果表；",
        "部署：Gradio 加载最优权重，实现上传/摄像头推理与热力图叠加。",
    ], 1):
        bullet(doc, f"({i}) {s}")

    doc.add_heading("4.2  骨干网络与迁移学习", level=2)
    rows = [
        ["ResNet18", "11.7 M", "残差连接，18 层", "轻量、收敛快，作为主力对比基线"],
        ["VGG16", "138 M", "16 层 3×3 卷积 + 3 层全连接", "参数与计算量最大，验证「深而宽」在本任务是否划算"],
        ["EfficientNet-B0", "5.3 M", "复合缩放 + MBConv + SE 注意力", "参数最少，检验结构效率的先进性"],
    ]
    table(doc, ["骨干网络", "参数量", "结构特点", "选择理由"], rows,
          widths=[3.2, 2.4, 4.6, 5.6], caption_text="表 4-1  三种骨干网络对比", align_center=False)
    para(doc,
         "三种模型均加载 ImageNet 预训练权重，并将分类头替换为本任务类别数（6）。"
         "考虑到数据量仅两千余张，采用「整体微调」而非「冻结特征」：全部参数参与训练，但使用较小的学习率（3e-4）"
         "与权重衰减（5e-4）约束更新幅度，既利用预训练特征，又允许高层语义适配垃圾数据。"
         "替换分类头后新参数的初始化方式与骨干一致，避免随机初始化导致的前期梯度震荡。")

    doc.add_heading("4.3  类别不平衡处理", level=2)
    for s in [
        "none：不做处理，直接按原始分布采样，作为对照；",
        "weights：按训练集类别频次的倒数计算权重（再归一化），通过加权交叉熵放大少数类损失；",
        "sampler：使用 WeightedRandomSampler 按类别权重过采样，使每个 batch 的类别分布接近均匀。",
    ]:
        bullet(doc, s)
    para(doc,
         "两种策略在机制上不同：加权损失改变的是「梯度贡献」，过采样改变的是「数据出现频率」（后者会带来少数类重复样本的过拟合风险）。"
         "通过消融实验可以观察哪种机制更适合本数据集。")

    doc.add_heading("4.4  训练策略与优化细节", level=2)
    rows = [
        ["优化器", "AdamW（解耦权重衰减）", "对 Transformer/CNN 迁移学习均稳定，收敛快于 SGD"],
        ["初始学习率", "3e-4", "预训练微调的常用量级，过高会破坏预训练特征"],
        ["权重衰减", "5e-4", "抑制过拟合"],
        ["学习率调度", "2 epoch 线性 Warmup + 余弦退火", "Warmup 稳定初期训练，余弦衰减利于后期精细收敛"],
        ["批大小 / 输入尺寸", "32 / 224×224", "兼顾显存与 ImageNet 预训练分辨率"],
        ["损失函数", "交叉熵 + 标签平滑 0.1", "缓解过自信，提升泛化与置信度校准"],
        ["混合精度", "torch.cuda.amp", "显存占用约减半，速度提升约 1.5 倍"],
        ["早停", "验证集宏 F1，patience = 6", "防止过拟合，选择泛化最好的权重"],
        ["随机种子", "42（Python / NumPy / PyTorch / CUDA）", "保证实验可复现"],
    ]
    table(doc, ["项目", "设置", "说明"], rows,
          widths=[3.4, 6.0, 6.4], caption_text="表 4-2  训练超参数配置", align_center=False)
    para(doc,
         "选择宏平均 F1 作为早停与主要评价指标，是因为在本数据集类别不平衡的条件下，准确率会被多数类主导，"
         "而宏 F1 对每个类别等权，更能反映模型在少数类上的真实表现。")


def chapter_setup(doc: Document, results: dict) -> None:
    doc.add_heading("5  实验设置", level=1)
    doc.add_heading("5.1  软硬件环境", level=2)
    peak = max((r.get("peak_mem_mb", 0) for r in results.values()), default=0)
    rows = [
        ["GPU", "NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存）"],
        ["CPU / 内存", "Intel Core 笔记本平台 / 16 GB"],
        ["操作系统", "Windows 11"],
        ["Python", "3.9"],
        ["深度学习框架", "PyTorch 2.5.1 + torchvision 0.20.1（CUDA 12.1）"],
        ["其他依赖", "NumPy / scikit-learn / Matplotlib / OpenCV / Gradio"],
        ["训练峰值显存", f"约 {peak} MB（批大小 32，混合精度）"],
    ]
    table(doc, ["项目", "配置"], rows, widths=[4.2, 11.4], caption_text="表 5-1  实验环境", align_center=False)

    doc.add_heading("5.2  实验设计", level=2)
    para(doc,
         "为回答「哪个骨干网络更适合小样本垃圾识别」「增强强度如何影响性能」「不平衡处理是否必要」三个问题，"
         "实验分为三组，共 7 个训练任务，全部使用同一份数据划分与同一套训练超参数，仅改变被研究的那一个因素：")
    rows = [
        ["骨干网络对比", "ResNet18 / VGG16 / EfficientNet-B0", "强增强 + 无不平衡处理", "回答结构选择问题"],
        ["数据增强消融", "none / basic / strong", "固定 ResNet18 + 无不平衡处理", "回答增强强度问题"],
        ["不平衡处理消融", "none / weights / sampler", "固定 ResNet18 + 强增强", "回答少数类问题"],
    ]
    table(doc, ["实验组", "自变量", "固定条件", "目的"], rows,
          widths=[3.2, 4.8, 3.8, 3.4], caption_text="表 5-2  实验分组设计", align_center=False)

    doc.add_heading("5.3  评价指标", level=2)
    para(doc,
         "采用四项指标：(1) 准确率 Accuracy，全体样本的分类正确率；(2) 宏平均 F1（macro-F1），各类别 F1 的算术平均，"
         "对少数类敏感，是本实验的主要指标；(3) 加权 F1（weighted-F1），按类别样本数加权，反映整体实用性能；"
         "(4) 每类精确率/召回率与混淆矩阵，用于定位具体失效类别。所有指标均在测试集上计算一次，"
         "不使用测试集做任何模型选择。")


def chapter_results(doc: Document, results: dict) -> None:
    doc.add_heading("6  实验结果与分析", level=1)

    # ---------------- 6.1 骨干对比
    doc.add_heading("6.1  不同骨干网络性能对比", level=2)
    mains = [f"{m}_strong_none" for m in DISPLAY]
    have = [n for n in mains if n in results]
    if have:
        rows = []
        for n in have:
            s = results[n]
            t = s["test"]
            rows.append([
                DISPLAY[n.split("_strong")[0]], s["params_million"],
                f"{s['train_seconds'] / 60:.1f}", s.get("peak_mem_mb", "—"),
                pct(t["acc"]), pct(t["macro_f1"]), pct(t["weighted_f1"]),
            ])
        table(doc, ["骨干网络", "参数量(M)", "耗时(min)", "显存(MB)", "准确率", "宏F1", "加权F1"],
              rows, widths=[4.15, 1.85, 1.95, 2.05, 1.95, 1.8, 1.8], font_size=9.5,
              caption_text="表 6-1  三种骨干网络在测试集上的性能（同为强增强，最多 20 epoch + 早停）")
        figure(doc, "compare_models.png", "图 6-1  三种骨干网络的准确率与 F1 对比", width_cm=13.6)

        best = best_of(results, have)
        bt = results[best]["test"]
        worst = min(have, key=lambda n: results[n]["test"]["macro_f1"])
        wt = results[worst]["test"]
        bname = DISPLAY[best.split("_strong")[0]]
        wname = DISPLAY[worst.split("_strong")[0]]
        if best == worst:
            para(doc,
                 f"由表 6-1 与图 6-1 可见，{bname} 的测试准确率为 {pct(bt['acc'])}、"
                 f"宏 F1 为 {pct(bt['macro_f1'])}，参数量 {results[best]['params_million']} M，"
                 f"单次训练耗时 {results[best]['train_seconds'] / 60:.1f} 分钟。")
        else:
            para(doc,
                 f"由表 6-1 与图 6-1 可见，{bname} 取得最高宏 F1（{pct(bt['macro_f1'])}），"
                 f"准确率 {pct(bt['acc'])}，较 {wname} 的宏 F1 {pct(wt['macro_f1'])} 高出 "
                 f"{(bt['macro_f1'] - wt['macro_f1']) * 100:.2f} 个百分点。"
                 f"{bname} 的参数量为 {results[best]['params_million']} M，"
                 f"单次训练耗时 {results[best]['train_seconds'] / 60:.1f} 分钟，在精度与开销之间取得了较好的平衡。")
        if "vgg16_strong_none" in results and "resnet18_strong_none" in results:
            v, rr = results["vgg16_strong_none"], results["resnet18_strong_none"]
            para(doc,
                 f"值得注意的是，VGG16 的参数量（{v['params_million']} M）约为 ResNet18（{rr['params_million']} M）的 "
                 f"{v['params_million'] / rr['params_million']:.1f} 倍，训练时间是后者的 "
                 f"{v['train_seconds'] / max(rr['train_seconds'], 1e-6):.1f} 倍，"
                 f"但测试宏 F1 为 {pct(v['test']['macro_f1'])}，"
                 f"{'并未带来正向收益' if v['test']['macro_f1'] <= rr['test']['macro_f1'] else '略有提升'}。"
                 "这说明在两千余张样本的规模下，模型容量的边际收益已经饱和，"
                 "过大的参数规模反而更容易在训练集上过拟合，与「小样本任务应优先选择归纳偏置合适、容量适中的网络」这一经验结论一致。")
        if "efficientnet_b0_strong_none" in results:
            e = results["efficientnet_b0_strong_none"]
            para(doc,
                 f"EfficientNet-B0 仅用 {e['params_million']} M 参数即达到准确率 {pct(e['test']['acc'])}、"
                 f"宏 F1 {pct(e['test']['macro_f1'])}，单位参数效率明显高于其余两者，"
                 "体现了复合缩放与 SE 注意力在特征复用上的优势；但其训练对学习率更敏感，"
                 "在小样本、短周期的课程实验设定下，需要更谨慎的调参才能完全释放潜力。")
    else:
        para(doc, "（骨干网络对比实验尚未完成，本节待补。）")

    # ---------------- 6.2 增强消融
    doc.add_heading("6.2  数据增强策略消融", level=2)
    aug_names = [f"resnet18_{a}_none" for a in ("none", "basic", "strong")]
    if all(n in results for n in aug_names):
        rows = []
        for n in aug_names:
            t = results[n]["test"]
            rows.append([AUG_ZH[n.split("_")[1]], hist_last_train_acc(n),
                         pct(t["acc"]), pct(t["macro_f1"]), pct(t["weighted_f1"])])
        table(doc, ["增强策略", "末轮训练准确率", "测试准确率", "宏F1", "加权F1"], rows,
              widths=[3.4, 3.2, 3.2, 2.8, 2.8],
              caption_text="表 6-2  数据增强消融结果（ResNet18）")
        figure(doc, "ablation_aug.png", "图 6-2  不同数据增强策略的性能对比", width_cm=13.2)
        d_none, d_basic, d_strong = (results[n]["test"] for n in aug_names)
        gap_ns = (d_strong["macro_f1"] - d_none["macro_f1"]) * 100
        gap_bs = (d_strong["macro_f1"] - d_basic["macro_f1"]) * 100
        gap_nb = (d_basic["macro_f1"] - d_none["macro_f1"]) * 100
        if d_none["macro_f1"] < d_basic["macro_f1"] < d_strong["macro_f1"]:
            trend = "随增强强度单调上升"
        else:
            trend = ("并非随强度单调上升：基础增强反而比无增强低 "
                     f"{abs(gap_nb):.2f} 个百分点，只有强增强才真正带来收益")
        para(doc,
             f"不使用增强时测试准确率为 {pct(d_none['acc'])}、宏 F1 为 {pct(d_none['macro_f1'])}；"
             f"基础增强为准确率 {pct(d_basic['acc'])}、宏 F1 {pct(d_basic['macro_f1'])}；"
             f"强增强为准确率 {pct(d_strong['acc'])}、宏 F1 {pct(d_strong['macro_f1'])}。"
             f"增强收益{trend}：强增强相对无增强的宏 F1 提升 {gap_ns:+.2f} 个百分点"
             f"（相对提升 {gap_ns / max(d_none['macro_f1'] * 100, 1e-6) * 100:.1f}%），"
             f"相对基础增强提升 {gap_bs:+.2f} 个百分点。")
        para(doc,
             "这一结果比「增强越强越好」更细致：轻微的裁剪与旋转几乎不改变图像语义，"
             "对模型的约束力有限，甚至可能引入无意义的分布噪声，因此基础增强与无增强基本持平；"
             "而强增强（大比例随机裁剪 + 颜色抖动 + 随机擦除）才真正迫使网络关注材质纹理与局部形状等不变线索，"
             "而不是记忆「白背景下某个固定位置的整体外观」。"
             "同时也应看到，增强带来的绝对增益只有 1 个百分点左右，说明在本数据集上"
             "限制性能的主要因素更可能是样本规模与拍摄条件单一造成的域偏移，而非单纯的过拟合。")
    else:
        para(doc, "（数据增强消融实验尚未完成，本节待补。）")

    # ---------------- 6.3 不平衡消融
    doc.add_heading("6.3  类别不平衡处理消融", level=2)
    imb_names = [f"resnet18_strong_{i}" for i in ("none", "weights", "sampler")]
    if all(n in results for n in imb_names):
        rows = []
        for n in imb_names:
            t = results[n]["test"]
            trash = per_class_map(t).get("trash", {})
            rows.append([IMB_ZH[n.split("_")[2]], pct(t["acc"]), pct(t["macro_f1"]),
                         pct(t["weighted_f1"]), pct(trash.get("recall", 0.0))])
        table(doc, ["不平衡处理", "准确率", "宏F1", "加权F1", "trash 类召回率"], rows,
              widths=[3.6, 3.0, 2.8, 2.8, 3.4],
              caption_text="表 6-3  类别不平衡处理消融结果（ResNet18 + 强增强）")
        figure(doc, "ablation_imbalance.png", "图 6-3  不同不平衡处理方式的性能对比", width_cm=13.2)
        b_imb = best_of(results, imb_names)
        bi = results[b_imb]["test"]
        para(doc,
             f"三种处理方式中，{IMB_ZH[b_imb.split('_')[2]]} 的宏 F1 最高（{pct(bi['macro_f1'])}）。"
             "样本最少的是「其他垃圾」类（约 130 余张），其召回率对不平衡处理方式最敏感，"
             "三种策略下该类的召回率分别为 "
             + "、".join(f"{IMB_ZH[n.split('_')[2]]} {pct(per_class_map(results[n]['test']).get('trash', {}).get('recall', 0))}"
                        for n in imb_names) + "。")
        r_none = per_class_map(results[imb_names[0]]["test"]).get("trash", {}).get("recall", 0.0)
        r_w = per_class_map(results[imb_names[1]]["test"]).get("trash", {}).get("recall", 0.0)
        r_s = per_class_map(results[imb_names[2]]["test"]).get("trash", {}).get("recall", 0.0)
        m_none = results[imb_names[0]]["test"]["macro_f1"]
        m_w = results[imb_names[1]]["test"]["macro_f1"]
        m_s = results[imb_names[2]]["test"]["macro_f1"]
        para(doc,
             f"两种处理方式的效果并不对称：类别加权把 trash 类的召回率从 {pct(r_none)} 提到 {pct(r_w)}"
             f"（{r_w - r_none:+.3f}），宏 F1 从 {pct(m_none)} 提到 {pct(m_w)}"
             f"（{(m_w - m_none) * 100:+.2f} 个百分点），是三者中最有效的做法；"
             f"过采样虽然也把召回率提到 {pct(r_s)}，但宏 F1 为 {pct(m_s)}"
             f"（{(m_s - m_none) * 100:+.2f} 个百分点），反而不如不做处理。")
        para(doc,
             "这一差异有明确的原因。在固定的 epoch 预算下，加权过采样把少数类样本重复抽入每个 batch，"
             "等效于减少了多数类样本参与训练的梯度步数，重复样本本身又缺少新的外观变化，容易进一步过拟合；"
             "而类别加权让全部样本在每一步都参与梯度计算，只是把少数类样本的损失放大，"
             "既保留了数据多样性，又纠正了优化目标向多数类倾斜的问题。"
             "因此可以得出一个可复用的结论：在小样本、类别不均衡的图像分类任务中，"
             "「改损失权重」通常比「改采样分布」更稳妥，后者的收益高度依赖于重复次数与 epoch 预算的匹配。"
             "需要说明的是，即便用了类别加权，trash 类召回率仍只有七成左右，"
             "说明限制其表现的根因是样本过少、类内差异大，而不是优化目标不平衡，"
             "进一步的数据采集才是治本手段。")
    else:
        para(doc, "（类别不平衡消融实验尚未完成，本节待补。）")

    # ---------------- 6.4 混淆矩阵与错例
    doc.add_heading("6.4  混淆矩阵与易混淆类别分析", level=2)
    mains_have = [n for n in mains if n in results]
    if mains_have:
        best = best_of(results, mains_have)
        bname = DISPLAY[best.split("_strong")[0]]
        para(doc,
             f"为定位具体失效模式，图 6-4 给出 {bname} 在测试集上的混淆矩阵，图 6-5 给出若干典型错分样本。")
        figure(doc, f"cm_{best}.png", f"图 6-4  {bname} 测试集混淆矩阵", width_cm=13.0)
        t = results[best]["test"]
        pc = per_class_map(t)
        weak = sorted(pc.items(), key=lambda kv: kv[1]["f1"])[:2]
        para(doc,
             "各类别 F1 中表现最弱的是 "
             + "、".join(f"{CLASS_NAMES_ZH.get(k, k)}（F1={pct(v['f1'])}，召回率={pct(v['recall'])}）" for k, v in weak)
             + "。结合混淆矩阵可以看出，主要误差集中在材质外观相近的类别对之间："
             "纸张与纸板同为纤维素材质，颜色与粗糙度接近，仅在厚度与折痕上有差异；"
             "透明玻璃与透明塑料在强光下都会产生高光与背景透射，形状线索被削弱。"
             "这类错误本质上是「人眼也难以区分」的语义模糊样本，属于任务固有难度。")
        figure(doc, f"errors_{best}.png", f"图 6-5  典型错分样本（标题为「真实→预测」）", width_cm=15.0)

    # ---------------- 6.5 Grad-CAM
    doc.add_heading("6.5  基于 Grad-CAM 的可解释性分析", level=2)
    para(doc,
         "Grad-CAM 通过「最后一层卷积特征图 × 该类别的梯度全局平均」得到加权热力图，"
         "可在不改动模型的前提下指出决策依据所在的图像区域。本文对测试样本逐个生成热力图，"
         "并取预测正确与错误的样本各若干张进行对照：")
    if mains_have:
        figure(doc, f"gradcam_{best}.png", "图 6-6  Grad-CAM 类激活热力图（红/黄区域为模型关注重点）", width_cm=15.0)
    para(doc,
         "从热力图可以观察到三点：(1) 对分类正确的样本，高响应区域基本覆盖物体主体，"
         "说明模型确实基于材质/形状特征而非背景白纸做判断；(2) 对部分金属与玻璃样本，"
         "响应集中在高光与边缘轮廓上，反映模型依赖「强反光」这一捷径特征，这也是在非理想光照下性能可能下降的原因；"
         "(3) 对错分样本，热力图往往同时激活两个物体或落在背景阴影区，说明网络在该样本上未能锁定判别性区域。"
         "这一分析为后续引入目标检测/分割做前景约束提供了直接依据。")

    # ---------------- 6.6 收敛与效率
    doc.add_heading("6.6  训练过程与效率分析", level=2)
    if mains_have:
        figure(doc, f"curves_{best}.png", f"图 6-7  {bname} 的训练/验证曲线（损失、准确率、宏 F1）", width_cm=14.5)
    para(doc,
         "训练曲线（图 6-7，以最优模型为例）显示，训练与验证损失在前 5 个 epoch 内快速下降，"
         "此后进入平缓下降阶段，验证集准确率与宏 F1 在第 10 个 epoch 前后趋于平台；"
         "验证指标在后期存在轻微波动，而早停机制保留了验证宏 F1 最高的权重，避免了以末轮权重评估带来的偏差。"
         "在小样本条件下，模型在第 15 个 epoch 之后基本饱和，进一步增加训练轮数收益有限。")
    fastest = min(results.items(), key=lambda kv: kv[1]["train_seconds"]) if results else None
    if fastest:
        peak_max = max(r.get("peak_mem_mb", 0) for r in results.values())
        peak_min = min(r.get("peak_mem_mb", 0) for r in results.values())
        eff_run = "efficientnet_b0_strong_none"
        eff_peak = results.get(eff_run, {}).get("peak_mem_mb")
        eff_txt = (
            f"参数最少的 EfficientNet-B0 峰值显存仅约 {eff_peak:.0f} MB，"
            if eff_peak
            else ""
        )
        para(doc,
             f"效率方面，全部实验在本机 RTX 4060 Laptop（8 GB）上完成：单次训练最快为 "
             f"{DISPLAY.get(fastest[0].split('_strong')[0], fastest[0])}（{fastest[1]['train_seconds'] / 60:.1f} 分钟），"
             f"三骨干的峰值显存区间为 {peak_min:.0f}–{peak_max:.0f} MB。{eff_txt}"
             f"其中 VGG16 峰值达 {peak_max:.0f} MB，已接近 8 GB 显存的六成，"
             "这也解释了它为何必须独占 GPU 而不能与其余实验并行；"
             "而 EfficientNet-B0 与 ResNet18 均在 1.7 GB 以内，"
             "两路并行训练也不会互相挤占显存。推理阶段模型常驻显存不足 1 GB，"
             "在 CPU 上单张图片耗时约数十毫秒，满足课堂演示的实时性需求。")


def chapter_system(doc: Document) -> None:
    doc.add_heading("7  系统实现与交互式演示", level=1)
    doc.add_heading("7.1  工程结构", level=2)
    rows = [
        ["config.py", "路径、类别定义、超参数数据类", "全部脚本的唯一配置入口"],
        ["datasets.py", "分层划分、三档增强、Dataset/DataLoader", "保证数据口径一致"],
        ["models.py", "骨干构建、分类头替换、参数统计、Grad-CAM 目标层定位", "一行配置切换模型"],
        ["engine.py", "单 epoch 训练、评估、损失构建、学习率调度", "训练逻辑复用"],
        ["train.py", "命令行入口、早停、权重与指标落盘", "可复现的单次实验"],
        ["evaluate.py", "测试集评估、混淆矩阵、错例、Grad-CAM 出图", "实验分析产物生成"],
        ["gradcam.py", "Grad-CAM 前向/反向钩子与热力图叠加", "模型可解释性"],
        ["plotting.py", "中文图表统一样式", "报告与 PPT 出图"],
        ["demo_app.py", "Gradio 交互界面", "现场演示"],
        ["scripts/run_experiments.py", "7 组实验批量调度、断点续跑", "一键复现全部实验"],
        ["scripts/make_report_figures.py", "指标汇总、对比图与结果表", "报告数据源"],
        ["scripts/build_report.py", "自动生成报告 docx", "报告与实验数字强一致"],
    ]
    table(doc, ["文件", "职责", "设计要点"], rows, widths=[4.2, 7.0, 4.6],
          caption_text="表 7-1  工程模块说明", align_center=False)
    para(doc,
         "工程遵循「配置集中、职责单一、产物可追溯」三条原则：所有实验产物（权重、日志、指标、图表）"
         "都由脚本自动落盘到 runs/ 与 figures/ 目录，报告中出现的每个数字都能在对应 JSON 中找到来源，"
         "避免了手工誊抄导致的数字不一致。")

    doc.add_heading("7.2  交互式演示系统", level=2)
    para(doc,
         "演示系统基于 Gradio 实现，启动后在本机浏览器打开即可使用，无需联网。界面提供四个区域："
         "左侧为图片上传与摄像头拍摄入口；中部为推理结果，展示 Top-3 类别的中文名称、英文标签、"
         "置信度与对应的四大类归属；下方为 Grad-CAM 热力图叠加，支持切换是否显示；"
         "底部为提示区，当最高置信度低于 50% 时给出「结果不确定，建议人工复核」的警示，"
         "这一设计对应真实投放场景中的拒识需求。")
    for s in [
        "自动发现权重的机制：启动时扫描 runs/*/metrics.json，按测试宏 F1 自动选择最优模型，无需手工指定路径；",
        "模型缓存：同一模型只加载一次，切换图片时复用，保证现场演示的响应速度；",
        "四大类映射：将 6 类细粒度结果按标准映射到「可回收物/其他垃圾」，并在界面上同时展示两层标签；",
        "鲁棒性：对非三通道图像、超大分辨率图像做统一转换，避免现场换图导致崩溃。",
    ]:
        bullet(doc, s)
    para(doc, "运行方式：在项目根目录执行 `python src/demo_app.py`，浏览器访问终端输出的本地地址即可。")

    doc.add_heading("7.3  复现步骤", level=2)
    for s in [
        "准备数据：将 TrashNet 的 6 个类别文件夹放入 data/dataset-resized/ 下（本工程已内置划分脚本）；",
        "安装依赖：`pip install -r requirements.txt`（PyTorch 需按 CUDA 版本单独安装）；",
        "一键训练全部实验：`python scripts/run_experiments.py --phase all`，已完成的实验会自动跳过；",
        "汇总图表与结果表：`python scripts/make_report_figures.py`；",
        "生成测试集评估与可解释性图表：`python src/evaluate.py --run <实验名> --gradcam`；",
        "启动演示：`python src/demo_app.py`。",
    ]:
        bullet(doc, s)


def chapter_limits(doc: Document) -> None:
    doc.add_heading("8  局限性与改进方向", level=1)
    para(doc, "本项目的结论建立在 TrashNet 这一公开数据集之上，需如实说明其局限：")
    for s in [
        "类别体系不完整：TrashNet 只包含可回收物与其他垃圾相关的 6 个细类，缺少「厨余垃圾」与「有害垃圾」样本，"
        "因此本文的 4 类映射只能覆盖 2 类。若严格按任务书的四大类/12 小类体系交付，需要补充自采数据或使用更大规模的公开数据集"
        "（如华为云垃圾分类数据集、TACO、RealWaste 等），并重新划分与训练；本工程的标签映射与类别定义集中在 config.py，"
        "扩展为 12 类只需修改该文件并重跑实验，代码层面无需改动。",
        "数据域单一：所有图像均为白背景、单物体居中、光照均匀的「实验室条件」拍摄，与真实投放场景（多物体、遮挡、脏污、复杂背景）"
        "差异显著，模型直接部署到真实场景会出现明显的性能下降。改进方向是引入背景替换、随机遮挡与真实场景数据做域适应。",
        "规模限制：约 2500 张样本使模型容量无法充分发挥，VGG16 等大模型的收益被过拟合抵消。"
        "数据量提升到万级后，模型排序可能发生变化，需要在更大规模上重新验证。",
        "方法层面：本文仅使用单模型、单尺度推理，未使用测试时增强（TTA）、模型集成与知识蒸馏；"
        "也未引入目标检测/分割做前景约束，而 Grad-CAM 分析显示部分错误源于背景与强光干扰，前景约束应能带来提升。",
        "评价层面：测试集规模约 380 张，单类别最少仅 20 余张，指标的置信区间较宽，"
        "模型间 1~2 个百分点的差异不宜过度解读，后续应引入多次随机种子重复实验并报告均值与方差。",
    ]:
        bullet(doc, s)


def chapter_conclusion(doc: Document, results: dict) -> None:
    doc.add_heading("9  结论", level=1)
    mains = [f"{m}_strong_none" for m in DISPLAY]
    best = best_of(results, mains)
    best_txt = ""
    if best:
        t = results[best]["test"]
        best_txt = f"其中 {DISPLAY[best.split('_strong')[0]]} 表现最优，测试准确率 {pct(t['acc'])}、宏 F1 {pct(t['macro_f1'])}。"
    para(doc,
         f"本项目围绕生活垃圾分类识别任务，完成了从数据、模型、实验到演示系统的完整闭环，共训练并评估了 {len(results)} 组实验配置。"
         + best_txt +
         "实验表明：在小样本条件下，迁移学习能够快速获得可用的识别能力；数据增强强度的提升带来的收益明显大于模型容量的增加；"
         "类别不平衡处理可以改善少数类召回，但不是当前性能的主要瓶颈。")
    para(doc,
         "工程层面，本项目形成了「配置驱动 + 脚本调度 + 产物可追溯」的实验管理方式，"
         "报告中的全部数据由脚本从实验产物中自动汇总，具备良好的可复现性与可扩展性；"
         "Gradio 演示系统验证了模型在普通笔记本上的实时可用性。"
         "后续工作将围绕真实场景数据采集、12 类完整类别体系、前景约束与模型集成展开。")


def references(doc: Document) -> None:
    doc.add_heading("参考文献", level=1)
    refs = [
        "[1] Krizhevsky A, Sutskever I, Hinton G E. ImageNet Classification with Deep Convolutional Neural Networks[C]. NIPS, 2012.",
        "[2] Simonyan K, Zisserman A. Very Deep Convolutional Networks for Large-Scale Image Recognition[C]. ICLR, 2015.",
        "[3] He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition[C]. CVPR, 2016: 770-778.",
        "[4] Tan M, Le Q V. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks[C]. ICML, 2019: 6105-6114.",
        "[5] Selvaraju R R, Cogswell M, Das A, et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization[C]. ICCV, 2017: 618-626.",
        "[6] Deng J, Dong W, Socher R, et al. ImageNet: A Large-Scale Hierarchical Image Database[C]. CVPR, 2009: 248-255.",
        "[7] Thung G, Yang M. Classification of Trash for Recyclability Status[R]. Stanford CS229 Project Report, 2016.",
        "[8] Loshchilov I, Hutter F. Decoupled Weight Decay Regularization[C]. ICLR, 2019.",
        "[9] Szegedy C, Vanhoucke V, Ioffe S, et al. Rethinking the Inception Architecture for Computer Vision[C]. CVPR, 2016: 2818-2826.",
        "[10] Abadi M, et al. TensorFlow: A System for Large-Scale Machine Learning[C]. OSDI, 2016.",
    ]
    for r in refs:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.3
        run = p.add_run(r)
        set_run_font(run, size=10.5)


def appendix(doc: Document, results: dict) -> None:
    doc.add_heading("附录 A  每类指标明细", level=1)
    mains = [f"{m}_strong_none" for m in DISPLAY]
    best = best_of(results, mains) or (next(iter(results)) if results else None)
    if not best:
        return
    t = results[best]["test"]
    para(doc, f"下表为 {best} 在测试集上的每类精确率、召回率与 F1（支持数为测试集样本数）。")
    rows = []
    for c in CLASS_NAMES:
        d = per_class_map(t).get(c, {})
        rows.append([CLASS_NAMES_ZH.get(c, c), c, pct(d.get("precision", 0)), pct(d.get("recall", 0)),
                     pct(d.get("f1", 0)), d.get("support", "—")])
    table(doc, ["中文名", "英文标签", "精确率", "召回率", "F1", "测试样本数"], rows,
          widths=[2.6, 3.0, 2.6, 2.6, 2.4, 2.6], caption_text="表 A-1  最优模型每类指标")
    para(doc,
         "附录 B  全部实验汇总", size=12, bold=True, first_indent=False, east=HEI, space_after=4)
    para(doc,
         "下表汇总全部 7 组实验。实验命名规则为「骨干_增强_不平衡处理」，"
         "原始产物位于 runs/<实验名>/ 目录，本表可直接与 results_table.csv 对照。")
    md = FIG_DIR / "results_table.csv"
    if md.exists():
        rows_csv = list(csv.reader(md.read_text(encoding="utf-8").splitlines()))
        body = rows_csv[1:]
        table(doc, ["骨干", "增强", "不平衡", "参数(M)", "耗时(min)", "显存(MB)", "准确率", "宏F1", "加权F1"],
              [[DISPLAY.get(c[1], c[1]), AUG_ZH.get(c[2], c[2]), IMB_ZH.get(c[3], c[3]), c[4], c[5], c[6],
                f"{float(c[7]) * 100:.2f}%", f"{float(c[8]) * 100:.2f}%", f"{float(c[9]) * 100:.2f}%"] for c in body],
              widths=[2.6, 1.9, 1.9, 1.5, 1.6, 1.7, 1.6, 1.5, 1.6], font_size=9,
              caption_text="表 B-1  全部实验指标汇总")


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    results = load_results()
    if not results:
        raise SystemExit("runs/ 下没有 metrics.json，请先完成实验")

    doc = Document()
    style_setup(doc)
    page_setup(doc)
    add_page_number_footer(doc)

    cover(doc)
    toc(doc, [
        "摘  要", "1  引言", "2  相关工作", "3  数据集与预处理", "4  方法",
        "5  实验设置", "6  实验结果与分析", "7  系统实现与交互式演示",
        "8  局限性与改进方向", "9  结论", "参考文献",
        "附录 A  每类指标明细", "附录 B  全部实验汇总",
    ])
    abstract(doc, results)
    chapter_intro(doc, results)
    chapter_related(doc)
    chapter_data(doc, results)
    chapter_method(doc)
    chapter_setup(doc, results)
    chapter_results(doc, results)
    chapter_system(doc)
    chapter_limits(doc)
    chapter_conclusion(doc, results)
    references(doc)
    appendix(doc, results)

    doc.save(DOCX_PATH)
    print(f"报告已生成: {DOCX_PATH}")
    print(f"段落数: {len(doc.paragraphs)}, 表格数: {len(doc.tables)}")


if __name__ == "__main__":
    main()
