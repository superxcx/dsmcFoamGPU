# 线程分配原文证据图片

配套报告：[原文伪代码、代码与线程分配](../../THREAD_MAPPING_EVIDENCE.md)。13 张 PNG 来自 6 篇用户导入的论文，保留原文代码、伪代码、正文与图形，仅做矩形裁剪及 180 dpi 栅格化。未改字、添加高亮或重画成“原图”。

[sources.json](sources.json) 逐图记录论文编号、DOI、原文件路径和 SHA-256、PDF 从 1 开始的页序、章节／Listing／Algorithm 编号、证据类别、裁剪框及像素尺寸。`crop_pdf_points` 的单位为 PDF point（1/72 英寸），不是像素。

在仓库根目录、已安装 PyMuPDF 的 Python 环境中运行：

```powershell
python docs/scripts/extract_thread_evidence.py
```

[脚本](../../scripts/extract_thread_evidence.py) 先与 [papers/manifest.json](../../../papers/manifest.json) 比对源文件 SHA-256，再导出图片及元数据。替换 PDF 时须重新核查页码、裁剪框和可读性，不能只更新哈希以跳过检查。

原图继续保留原作者／出版方权利，仓库未为这些第三方材料追加授权。报告中的中文解释与带省略标记的代码摘录应与原图区分；这些材料不能独立构建运行求解器。
