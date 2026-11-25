# 横向性能数据说明

[返回首页](../../README.md) · [完整报告](../GPU_DSMC_COMPARISON.md#performance) · [下载 performance.csv](performance.csv)

新增 [thread_grid_mapping.csv](thread_grid_mapping.csv)：10 篇论文的 11 条实现记录（Li 2022 分 CPU／GPU 两条），列出编程路线、网格类型、运动 thread 对象、碰撞 thread 对象和 PDF 定位。逐项解释及代码证据见[线程与网格专表](../THREAD_GRID_MAPPING.md)。它不属于下面的性能测量记录。

原文伪代码、Listing、算法图与配套线程配置截图见[线程分配证据页](../THREAD_MAPPING_EVIDENCE.md)；[逐图元数据](../assets/thread-evidence/sources.json)记录源 PDF、页码与哈希，不作为性能测量数据。

`performance.csv` 含 64 条文献记录／派生指标，覆盖 9 篇论文／版本。它不是 64 次新实验，也不是各求解器在同一平台上的横评。文件采用 UTF-8 BOM，便于中文表格软件打开；效率用比例保存，例如 `0.65` 表示 65%。

## 字段

| 字段 | 含义 |
| --- | --- |
| record_id | 唯一记录编号 |
| implementation / source_id | 软件和论文版本；来源编号对应报告末尾的文献表 |
| case | 算例及测试类型 |
| metric | runtime、cpu_speedup、strong_speedup、strong_efficiency、weak_efficiency、throughput、normalized_runtime、tested_gpu_count 或 oom_observed |
| value / value_high | 单个数值；有读图范围时分别为下界／上界，不是置信区间 |
| unit | 秒、倍数、比例、百万粒子步每秒、GPU 数、布尔值等 |
| evidence | reported（原文报告）、digitized_approx（读图近似）、derived（推算）、derived_from_digitized（读图后推算）、figure_label（图标签）或 not_available（不足以记录） |
| gpu / gpu_count | 设备型号或仅已知的平台名，以及该结果的 GPU 数 |
| baseline_gpu_count / baseline | GPU 扩展基准卡数及明确的比较对象；CPU 基线另写在 baseline 中 |
| cells / particles / steps | 算例规模与步数；平均叶数、约数、派生格数等在 notes 中注明 |
| source_location | 章节、图表和页码；PDF 页序与印刷页码分别写明 |
| notes | 公式、近似性、原文矛盾、范围和限制 |

**空字段表示未报告、未充分核查或不适用，不表示零。** `oom_observed=1` 表示明确观察到该测试无法运行，不能填成运行时间 0。Goldsworthy 保留一条 `not_available` 行，提醒其当前完整性能数据缺失。整卡实际峰值显存没有充分数据，因此未新增虚假的显存测量列或排名。

`evidence=reported` 只表示来自原文，原文约数仍是约数；是否近似需结合 notes。数值小数位由算术产生时，不代表额外测量精度。Comet 读图范围在 CSV 中保留除法结果，报告正文按读图精度近似表达。

## 来源与计算

| 数据组 | 输入源 | 处理 |
| --- | --- | --- |
| Gladkov | [已有 Table 2 CSV](../../notes/data/gladkov_2012_table2.csv)、[笔记](../../notes/Gladkov_2012_GPU_DSMC_Parallel_Reading_Notes.md) | `T_s = runtime_ms/1000`；`Q_M = particles*steps/T_s/10^6`；最高 65× 为另一配置，不反推其时间 |
| Lo | [原论文 PDF](../../papers/Development%20of%20parallel%20direct%20simulation%20Monte%20Carlo%20method.pdf)，PDF p.5／印刷 p.118，Table 1 | 原表直接转录时间及加速；重新核查 OOM 文字。CPU 时间 Case 1 为 14174.5 s，Case 2 为 54359.3 s，表内加速比经过原文四舍五入 |
| CHAOS 2015 | [已有性能 CSV](../../notes/data/chaos_2015_performance.csv) | `E_8 = (T_1/T_8)/8`；粒子数有原文冲突，未强填单一数值 |
| CHAOS 2017 | [原论文 PDF](../../papers/Advanced%20parallelization%20strategies%20using%20hybrid%20MPI-CUDA%20octree%20DSMC%20method%20for%20modeling%20flow%20through%20porous%20media.pdf)，Tables 1–3、Figs.14–18 | 效率及规模按对应算例记录；120% 为弱扩展读图近似；外流叶数为 Table 1 平均值 |
| SPARTA | [已有 Fig.5 CSV](../../notes/data/sparta_2019_fig5_digitized.csv)、[原图和笔记](../../notes/SPARTA_2019_Petaflop_DSMC_Reading_Notes.md) | 605／140 得约 4.3×；网格数由 10 粒子／格派生；Fig.6 最大卡数单列，不生成未经读取的扩展效率 |
| Li | [笔记与 Fig.9 原图](../../notes/Li_2022_Unstructured_DSMC_Reading_Notes.md) | `E(p) = [S_CPU(p)/S_CPU(1)]/p`，须各点使用同一 CPU 基线；Fig.10 不作为独立证据 |
| Comet | [弱扩展 CSV](../../notes/data/comet-2024-2025/weak_scaling.csv)、[强扩展 CSV](../../notes/data/comet-2024-2025/strong_scaling.csv)、[来源](../../notes/assets/comet-2024-2025/SOURCES.md) | 弱扩展 `E=1/T_normalized`；强扩展 `S=Y_64/4`、`E=Y_64/64`；二维末点 Y≈43–44，三维≈33–34 |

对 SPARTA，只记录实际读到的 V100 图例范围（1M、8M、128M、1B、8B）和卡数；图例缩写不自动转为精确整数，更不能把 BG/Q 面板的 1T 当作 GPU 粒子规模。Comet 的 Polaris 平台名也不自动补出每次实验的 GPU 显存容量。

更新时先修改证据和来源，再更新 CSV 与正文。只有在相同算例、粒子／网格规模、步数、精度和硬件口径下，才能直接比较不同记录的时间或吞吐；同一行给出了 GPU 数并不保证它属于严格强扩展实验。
