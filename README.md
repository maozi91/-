# CV-2 生活垃圾分类识别系统

深度学习综合实践大作业（天津天狮学院 · 应用型本科大三）——计算机视觉图像分类方向。

基于 PyTorch 实现生活垃圾图像的细粒度分类，对比三种 CNN 骨干网络，
完成数据增强与类别不平衡两组消融实验，并给出可交互 Demo 与 Grad-CAM 可解释性分析。

---

## 一、快速开始

```bash
# 1. 创建环境（建议 Python 3.9 + CUDA 11.8/12.x）
python -m venv .venv
.venv\Scripts\activate                       # Windows
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 准备数据（约 43MB，2527 张图片，6 个类别）
#    下载 dataset-resized.zip 后解压，保证目录结构为：
#    data/dataset-resized/{cardboard,glass,metal,paper,plastic,trash}/*.jpg
mkdir -p data && cd data
curl -L -o dataset-resized.zip https://hf-mirror.com/datasets/garythung/trashnet/resolve/main/dataset-resized.zip
unzip dataset-resized.zip && cd ..

# 3. 训练（单次实验）
python src/train.py --model resnet18 --aug strong --imbalance none --epochs 20

# 4. 批量复现全部 7 组实验（中断后重跑可续做）
python scripts/run_experiments.py --phase all

# 5. 生成报告图表与结果表
python scripts/make_report_figures.py

# 6. 单模型评估（混淆矩阵 / 错例 / Grad-CAM）
python src/evaluate.py --run resnet18_strong_none --gradcam

# 7. 启动可视化 Demo
python src/demo_app.py --run resnet18_strong_none
```

## 二、目录结构

```
cv2-garbage/
├── data/
│   ├── dataset-resized/          # TrashNet 图片（6 类）
│   └── splits.json               # 固定的分层划分，保证所有实验同一份数据
├── src/
│   ├── config.py                 # 唯一配置入口：路径、类别、映射、超参数
│   ├── datasets.py               # 分层划分、三档数据增强、不平衡采样
│   ├── models.py                 # ResNet18 / VGG16 / EfficientNet-B0
│   ├── engine.py                 # 训练 / 评估循环、warmup+余弦调度
│   ├── train.py                  # 训练入口（AMP、早停、日志、指标落盘）
│   ├── evaluate.py               # 混淆矩阵、分类报告、错例、Grad-CAM
│   ├── gradcam.py                # 自实现 Grad-CAM（两个 hook）
│   ├── plotting.py               # 统一的作图工具（中文字体、配色）
│   └── demo_app.py               # Gradio 交互 Demo
├── scripts/
│   ├── run_experiments.py        # 7 组实验的批量编排（断点续跑）
│   ├── make_report_figures.py    # 汇总指标 → 对比图 / 结果表
│   ├── build_report.py           # 自动生成中文 Word 报告
│   ├── build_pptx.py             # 自动生成汇报 PPT
│   └── check_demo.py             # 无界面自检 Demo 推理链路（12 张样图）
├── runs/<实验名>/                # best.pt, history.json, metrics.json, train.log（不入库）
├── figures/                      # 报告与 PPT 用的所有图
├── demo_samples/                 # Demo 示例图片（测试集抽样，每类 2 张）
├── docs/                         # 实验报告 docx+pdf、汇报 pptx+pdf、答辩问答、演示视频分镜脚本
├── 提交清单.md                    # 按评分表逐项对照
└── 提交页填写说明.md               # 提交页三段话术（仓库/PPT/视频/补充说明）
```

## 三、实验设计

| 组别 | 变量 | 配置 |
| --- | --- | --- |
| 主对比 | 骨干网络 | ResNet18 / VGG16 / EfficientNet-B0（ImageNet 预训练，强增强） |
| 消融 A | 数据增强 | 无增强 / 基础增强（翻转+旋转）/ 强增强（RRC+颜色扰动+擦除） |
| 消融 B | 类别不平衡 | 无处理 / 类别加权损失 / 加权过采样 |

统一条件：输入 224×224，batch 32，AdamW（lr=3e-4，wd=5e-4），
warmup 2 epoch + 余弦退火，label smoothing 0.1，最多 20 epoch，
以验证集宏 F1 早停（patience=6），最终在测试集上报告指标。

## 四、数据与标签

TrashNet 共 2527 张图片、6 个细粒度类别（cardboard 403 / glass 501 / metal 410 /
paper 594 / plastic 482 / trash 137），类别明显不均衡（最多:最少 ≈ 4.3:1）。

细粒度类别按生活垃圾分类口径映射到四大类：
纸板、玻璃、金属、纸张、塑料 → **可回收物**；其他垃圾 → **其他垃圾**。
原始数据集不含厨余垃圾与有害垃圾样本，这是本项目的公开数据局限，
已在报告"局限与改进"一节说明。

## 五、生成报告与 PPT

```bash
python scripts/build_report.py     # → docs/CV2_生活垃圾分类识别系统_实验报告.docx
python scripts/build_pptx.py       # → docs/CV2_生活垃圾分类识别系统_汇报.pptx
```

两份文稿的正文与图表在运行时从 `runs/*/metrics.json` 与 `figures/*.png` 读取，
改完实验重跑脚本即可自动同步，不需要手工改数字。

## 六、结果

7 组实验全部完成（单卡 RTX 4060 Laptop 8GB，最多 20 epoch + 早停），核心数字：

| 实验 | 准确率 | 宏 F1 | 参数量 | 训练耗时 | 峰值显存 |
| --- | --- | --- | --- | --- | --- |
| **efficientnet_b0_strong_none（最优）** | **93.14%** | **90.03%** | 4.02 M | 12.3 min | 1520 MB |
| resnet18_strong_weights | 91.82% | 89.93% | 11.18 M | 11.7 min | 1693 MB |
| resnet18_strong_none | 91.82% | 88.48% | 11.18 M | 11.6 min | 1693 MB |
| resnet18_basic_none | 90.77% | 87.28% | 11.18 M | 10.6 min | 1693 MB |
| resnet18_strong_sampler | 90.50% | 87.81% | 11.18 M | 11.1 min | 1693 MB |
| resnet18_none_none | 89.71% | 87.77% | 11.18 M | 9.3 min | 1693 MB |
| vgg16_strong_none | 91.56% | 87.71% | 134.29 M | 16.2 min | 5967 MB |

三条结论：
1. 骨干对比：EfficientNet-B0 以 1/3 于 ResNet18、1/33 于 VGG16 的参数量取得最高精度，
   小样本场景下容量不是瓶颈；
2. 增强消融：强增强相对无增强宏 F1 +0.71 个百分点，基础增强甚至略低于无增强（−0.49）；
3. 不平衡消融：类别加权把 trash 召回从 57.14% 提到 76.19%（宏 F1 +1.45），过采样反而下降。

完整表格见 `figures/results_table.md`、`figures/results_table.csv`（由 `scripts/make_report_figures.py` 自动生成）。

## 七、关于仓库与权重

本仓库只提交**代码、实验脚本、报告、PPT 与图表**（约 11 MB）。以下内容**不入库**，属于环境或大文件：

| 内容 | 体积 | 获取方式 |
| --- | --- | --- |
| `data/dataset-resized/` | 88 MB | TrashNet（Kaggle: `ashwin9798/trashnet`，或 HuggingFace 镜像 `garythung/trashnet` 的 `dataset-resized.zip`），解压后放入 `data/` |
| `runs/<实验名>/best.pt` | 每份 21–528 MB | 跑一次 `python scripts/run_experiments.py --phase all` 即可按本仓库的超参复现；也可只跑单个：`python src/train.py --model efficientnet_b0 --aug strong` |
| `.venv/` | 5 GB | 按「一、快速开始」自建 |

仓库里的 `figures/` 与 `docs/` 是与 `runs/*/metrics.json` 一一对应的实验产物，
报告和 PPT 中的每个数字都能在 `figures/results_table.csv` 中找到来源。

## 八、文档索引

- `docs/CV2_生活垃圾分类识别系统_实验报告.pdf` —— 23 页中文实验报告（提交用，排版固定）
- `docs/CV2_生活垃圾分类识别系统_实验报告.docx` —— 可编辑源文件
- `docs/CV2_生活垃圾分类识别系统_汇报.pdf` / `.pptx` —— 14 页答辩汇报（pptx 每页带演讲备注）
- `docs/答辩问答.md` —— 27 道答辩备答 + 可能被问倒的点
- `docs/演示视频分镜脚本.md` —— 1–2 分钟演示视频的逐秒分镜与旁白稿
- `提交清单.md` —— 按评分表逐项对照 + 现场演示步骤 + 三人分工
- `提交页填写说明.md` —— 提交页要填的四栏，含可直接粘贴的话术
