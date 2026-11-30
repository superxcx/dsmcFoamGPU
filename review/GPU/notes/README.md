# DSMC GPU 论文阅读笔记

[仓库首页](../README.md) · [综合分析报告](../docs/GPU_DSMC_COMPARISON.md) · [网格与线程整合报告](../docs/DSMC_THREAD_MAPPING_REPORT.md) · [原论文目录](../papers/README.md)

各篇主文统一放在本目录。Comet 2024／2025 的二维、三维报告合为一份，与其他论文笔记平级管理。

| 笔记 | 主要内容 |
| --- | --- |
| [Gladkov 2012](Gladkov_2012_GPU_DSMC_Parallel_Reading_Notes.md) | CUDA 线程分配、粒子索引、随机数与性能 |
| [Goldsworthy 2014](DSMC_GPU_CUDA_Reading_Notes.md) | 按单元组织线程、shared memory、碰撞子单元与自适应网格 |
| [Lo 2014](Lo_2014_CutCell_GPU_DSMC_Reading_Notes.md) | cut-cell、TAS／VTS、单 GPU 加速与显存限制 |
| [CHAOS 2015](CHAOS_Octree_DSMC_Reading_Notes.md) | Morton 八叉树、粒子重排与 MPI–CUDA 混合并行 |
| [CHAOS 2017](CHAOS_2017_MPI_CUDA_Porous_Media_Reading_Notes.md) | 八叉树森林、加权分区、多孔介质与多卡扩展 |
| [SPARTA 2019](SPARTA_2019_Petaflop_DSMC_Reading_Notes.md) | Kokkos、RCB 负载均衡、ghost 与粒子迁移 |
| [Li 2022](Li_2022_Unstructured_DSMC_Reading_Notes.md) | 非结构网格、OpenMP／OpenACC 与 MPI 通信 |
| [Comet 2024／2025：2D/3D 合并报告](Comet_2024_2025_GPU_DSMC_Reading_Notes.md) | Kokkos／PUMIPic、三角形／四面体网格、代码与强弱扩展 |

CHAOS PIC–DSMC 2018 的网格与线程核查收录在[逐篇对照表](../docs/THREAD_GRID_MAPPING.md)，当前没有另设单篇阅读笔记。

## 配套资料

| 目录 | 管理内容 | Comet 入口 |
| --- | --- | --- |
| `assets/` | 原图、重绘图、流程图及来源元数据 | [图片来源](assets/comet-2024-2025/SOURCES.md) |
| `data/` | 原表、读图近似和派生指标 | [强弱扩展数据口径](data/comet-2024-2025/README.md) |
| `code/` | 论文代码节选 | [移动与碰撞节选](code/comet-2024-2025/README.md) |
| `previews/` | 本地网页预览 | [Comet 预览](previews/comet-2024-2025.html) |
| `scripts/` | 图表与预览生成脚本 | [预览生成脚本](scripts/build_comet_preview.py) |
| `archives/` | 原导入包与旧说明 | [Comet 归档](archives/comet-2024-2025/README.md) |

优先维护 Markdown 主文。移动配套资料时同步更新正文、横向报告和来源元数据中的链接；网页预览是生成时的快照，需在正文修改后重新生成。
