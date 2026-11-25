# SPARTA 图表来源与重建

本目录服务于 [SPARTA 阅读笔记](../../SPARTA_2019_Petaflop_DSMC_Reading_Notes.md)。文献为 Plimpton et al., *Physics of Fluids* 31, 086101 (2019)，[DOI](https://doi.org/10.1063/1.5108534)。

| 文件 | 用途与来源 |
| --- | --- |
| `overall_workflow.mmd` | 根据论文 §2.2、§2.8 整理的 Mermaid 概念流程；笔记内直接嵌入，GitHub 可渲染 |
| `performance_fig5.png` | 适合 README 展示的 300 dpi 性能重绘图 |
| `performance_fig5.svg` / `.pdf` | 同一图的矢量导出，保留可编辑文字 |
| `paper_fig05_single_device.png` | 作者稿 PDF p.15，Fig. 5 的原图裁切，用于核对 |
| `paper_fig06_strong_scaling.png` | 作者稿 PDF p.16，Fig. 6 的原图裁切，保留四个面板及各自坐标 |
| `figure_sources.json` | 文献来源、原 PDF 的 SHA-256、裁切坐标及数字化说明 |
| `performance_fig5.alignment.json` | 新图的绘图区检查记录；单面板，不适用多面板对齐检查 |

## 设计与数据口径

性能重绘图只回答一个问题：**同一个 SPARTA 碰撞基准，为什么不能用单一倍数概括 CPU／GPU 性能？**使用一个曲线面板，展示工作量规模与吞吐率的关系。GPU 用蓝色突出，CPU／KNL 通过颜色、点形及线型共同区分。

数据为原图的图像读数，保存在 [CSV](../../data/sparta_2019_fig5_digitized.csv)，不是作者原始计时记录。取整到 5 million particle-steps/s 仅表达显示精度，不是误差上界。保留原图全部 37 个可见点；V100 原图缺少 64M／128M 测试点，因此曲线在 32M 结束。未进行平滑拟合或外推，也未构造统计误差条。

Fig. 6 直接保留原图，不重新数字化或重排四个面板。原图两个上下面板中的坐标范围与设备口径不同，应结合正文读图说明比较。

## 重建方法

从仓库根目录执行：

```bash
python -m pip install matplotlib numpy
python notes/scripts/build_sparta_figures.py
```

若要从作者稿重新裁图、数字化并绘图，另安装 PyMuPDF，并通过参数提供 PDF：

```bash
python -m pip install pymupdf
python notes/scripts/build_sparta_figures.py --paper /path/to/paper.pdf
```

`--paper` 的校准针对笔记所用的 27 页作者稿；正式排版版本的页码、坐标可能不同。默认不传该参数时，仅使用随附 CSV 重建性能图。

## 检查记录

- 新图尺寸为 10.8 × 6.4 英寸；PNG 3240 × 1920 像素，SVG／PDF 保留文字。
- Python 源码预检：18 项通过、0 项失败。3 项提示涉及 TIFF、600 dpi 和期刊版心宽度；本图用于 GitHub 阅读，采用 PNG 300 dpi 与屏幕展示尺寸，并提供矢量版，因此不按期刊投稿规格处理。
- 最终 PDF 最小字号 9 pt，超过 5 pt 检查阈值；自动文字／线条碰撞检查为 0 fail、0 warn。
- 人工查看了重绘曲线和两个原图裁切：图例、曲线、坐标标签及 V100 曲线终点可见，无裁切丢点。
- 对齐检查：新图为单绘图区，记录为不适用；原 Fig. 6 为现成图像裁切，未对其四个面板重新排版，也未声称通过新布局的自动对齐检查。
- Fig. 5 和 Fig. 6 均只裁去图外内容，无局部擦除、改色、对比度调整或拼接。

重绘是便于阅读的近似复现；引用精确数值或再次计算性能指标时，应先核对原图及作者数据。
