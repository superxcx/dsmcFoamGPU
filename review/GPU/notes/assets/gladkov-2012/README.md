# 性能图与数据说明

本目录的图由 Gladkov 等（2012）论文 Table 2 重绘。出处：[10.1177/0037549711418787](https://doi.org/10.1177/0037549711418787)，PDF 第 11 页，刊页 690；原文 Figure 22 也展示同组耗时。

- 原始表格数据：[gladkov_2012_table2.csv](../../data/gladkov_2012_table2.csv)。包含全部 4 个配置，按粒子数升序排列，没有删除数据点。密度取自 Table 2；步数、物理时间和网格数由同节正文补充。
- 派生指标：[gladkov_2012_performance_derived.csv](../../data/gladkov_2012_performance_derived.csv)。仅由原文数据换算，没有新跑算例。
- 绘图脚本：[build_gladkov_2012_performance.py](../../scripts/build_gladkov_2012_performance.py)。依赖 Python、NumPy、Matplotlib，从仓库根目录执行 `python notes/scripts/build_gladkov_2012_performance.py` 可重建。

## 图的含义

单面板定量图回答“固定网格与时间步数时，粒子数增加后，单 GPU 总耗时如何变化”。蓝色点和线为原文报告的 GPU 耗时；连接线用于引导阅读，不是拟合曲线。

灰色虚线为以最小算例为基准的粒子数正比参考线：`T_ref(N) = T_small * N / N_small`。它不是 CPU 实测、不是理想并行加速线，也不证明算法复杂度。全部 4 组均使用 32,768 个 DSMC 单元和 200,000 个时间步；密度及每单元粒子数随配置变化。

**图支持的结论：**最大与最小算例间，粒子数增加到 8 倍，耗时增加到约 6.27 倍，按粒子数归一化的平均吞吐量增加约 27.6%。这不是多 GPU 强／弱扩展结果。

**统计信息：**原文未报告 Table 2 耗时的重复次数、均值／中位数定义及方差，故展示报告值，不添加误差条或显著性检验。没有从缺失的 Figure 23 或 Tables 3–4 补造数据。

## 文件与导出

- `performance_runtime.png`：供 GitHub Markdown 显示，300 dpi。
- `performance_runtime.svg`：可编辑文字的矢量图。
- `performance_runtime.pdf`：矢量导出，用于文字与布局检查。
- `performance_runtime.alignment.json`：单面板，不适用跨面板对齐检查。

图幅为 7.2 × 4.6 英寸，最小设计字号 8 pt，白底、单信号色；坐标轴从零开始。图的全部绘制和导出使用 Python/Matplotlib，未使用 AI 图像生成。

## 最终检查

2026-11-25：最终 PDF 的实际最小文字字号为 8 pt，文字／线条碰撞检查为 0 项失败、0 项警告；完成 PNG 目视检查。单面板的跨面板对齐检查为不适用。

源代码检查没有失败项；关于未导出 TIFF 和使用 300 dpi 的两项提示已按用途审阅：本图用于 GitHub 阅读笔记，以 300 dpi PNG 显示，同时保留可编辑 SVG 与矢量 PDF，不作为期刊最终提交的栅格文件。
