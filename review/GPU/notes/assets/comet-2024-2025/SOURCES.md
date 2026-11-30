# 来源与说明

[返回主文](../../Comet_2024_2025_GPU_DSMC_Reading_Notes.md#sources)

主文统一使用 P1（2024 二维论文）和 P2（2025 三维论文）编号。所有页码均为 PDF 顺序页。原始全文未打包。

## P1 · 2024

Chonglin Zhang. *Comet: Development of an Unstructured Mesh Direct Simulation Monte Carlo Code on GPUs*.

DOI：[10.2514/6.2024-3951](https://doi.org/10.2514/6.2024-3951)

所读文件：zhang-2024.pdf

页数：12

SHA-256：c24a076da036b991d368b6388fe7064c1c020a418e14efffc949c41c693168f4

## P2 · 2025

Chonglin Zhang. *Comet-3D: GPU-accelerated Three-Dimensional Direct Simulation Monte Carlo Code Using Unstructured Mesh*.

DOI：[10.2514/6.2025-1532](https://doi.org/10.2514/6.2025-1532)

所读文件：zhang-2025-comet-3d-gpu-accelerated-three-dimensional-direct-simulation-monte-carlo-code-using-unstructured-mesh.pdf

页数：19

SHA-256：d542393f13647e5328e8ee5e5abf98d28c8a11bc254eafa8af4ae7cd1df294d8

## 图像来源

| 文件 | 出处 | PDF 页 |
|---|---|---|
| [picpart.png](picpart.png) | P1 · Fig.1｜PICpart核心与buffer网格 | 3 |
| [movement-listing.png](movement-listing.png) | P1 · Listing 1｜element、pid和mask分别是什么 | 4 |
| [collision-listing.png](collision-listing.png) | P1 · Listing 2续｜格内候选对顺序执行、随机状态归还 | 7 |
| [weak-scaling.png](weak-scaling.png) | P1 · Fig.10｜固定空间网格下的group弱扩展 | 11 |
| [strong-scaling-2d-3d.png](strong-scaling-2d-3d.png) | P2 · Fig.15｜强扩展从4卡起，理想线按GPU数画 | 15 |
| [profiling-roofline-memory.png](profiling-roofline-memory.png) | P2 · Figs.18–19｜Roofline和内存吞吐不是显存容量图 | 17 |
| [profiling-timeline.png](profiling-timeline.png) | P2 · Fig.16｜一步DSMC中的操作时间线 | 16 |
| [weak-scaling-3d.png](weak-scaling-3d.png) | P2 · Fig.14: 3D Orion weak scaling | 14 |
| [profiling-throughput.png](profiling-throughput.png) | P2 · Fig.17: inelastic collision kernel throughput | 16 |

归一化裁剪坐标见 [source-metadata.json](source-metadata.json)。图像保留原始数值；两篇弱扩展图的颜色含义不同，主文按各自图例解读。

## 代码与重建图

[代码文件](../../code/comet-2024-2025/README.md)来自 P1 的用户提供片段，未被标作 P2 全部模型实现。[五步图](overview.svg)介绍 P1 架构；[执行依赖图](execution.svg)为据 P1 重建的中文示意。

## 证据与权利范围

原图和代码节选保留原作者／出版方权利。两篇原论文分别标注 Copyright © 2024 / 2025 by Chonglin Zhang，发表于 AIAA 并获许可。本包未为原文材料声明额外的 MIT、CC BY 等授权。

中文分析、图表读值与算术推算单独标注；原文没报告的实现保留为未知。没有重新编译作者求解器、实测硬件或复现性能，代码片段不是独立可编译工程。
