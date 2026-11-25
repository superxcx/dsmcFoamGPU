# 代码片段说明

[返回正文](../../Comet_2024_2025_GPU_DSMC_Reading_Notes.md#kernels)

这两个文件整理自用户提供的论文代码，去掉了 PDF 行号、页眉、水印文字及复制转义，并统一了缩进。少量注释改写用于说明上下文，计算逻辑保留。

| 文件 | 原文位置 | 用途 |
|---|---|---|
| [movement_excerpt.cpp](movement_excerpt.cpp) | PDF p.4，Listing 1 | 说明按粒子并行及 e、pid、mask 接口 |
| [elastic_collision_excerpt.cpp](elastic_collision_excerpt.cpp) | PDF p.6–7，Listing 2 | 说明按格并行、格内顺序碰撞与随机状态获取／归还 |

它们是阅读片段，缺少完整类型、初始化和工程环境，未作为可编译示例验证。移动片段没有展开结果写回；碰撞片段保留原文的 pid_d、pids 等变量名和省略的外部上下文。

出处：Chonglin Zhang, *Comet: Development of an Unstructured Mesh Direct Simulation Monte Carlo Code on GPUs*, 2024. DOI：[10.2514/6.2024-3951](https://doi.org/10.2514/6.2024-3951)。
