# DSMC-GPU：软件框架、Kernel、存储与性能对比

整理 DSMC 在 GPU 上的算法设计与实现，包括网格与粒子组织、算子拆分、随机数、显存容量、负载均衡和多 GPU 扩展。网格与线程映射已核查当前导入的 **10 篇论文全文**（2012–2025，含新增 CHAOS PIC–DSMC 2018）；原综合性能报告覆盖其中 9 篇。

**[阅读完整分析报告](docs/GPU_DSMC_COMPARISON.md)** · [性能对比 CSV](docs/data/performance.csv) · [数据口径](docs/data/README.md) · [仓库结构与维护](docs/REPOSITORY_GUIDE.md)

**[逐篇网格类型与 thread 映射表](docs/THREAD_GRID_MAPPING.md)** · [线程表 CSV](docs/data/thread_grid_mapping.csv) · [10 篇原论文全文](papers/README.md)

**[原文伪代码、代码与线程分配证据](docs/THREAD_MAPPING_EVIDENCE.md)**：6 篇论文、13 处原文裁剪，附 PDF 页码与关键行解读。

**[GPU DSMC 网格与 Kernel 线程映射调研报告](docs/DSMC_THREAD_MAPPING_REPORT.md)**：整合 10 篇论文、11 条实现记录、网格分类、移动／碰撞线程对象和原文证据，可直接查看。

本仓库是文献分析与证据资料库，含代码节选，没有完整可运行的求解器。下列性能来自文献报告、读图和明确标注的推算，不是本仓库实测。当前资料不能支持公平的跨框架速度／显存排名。更新：2026-11-25。

## 框架与设计总览

Kokkos 是 **C++ 并行库**；OpenACC 是编译器指令接口；CUDA 是 GPU 编程平台。通过 Kokkos 的 CUDA 后端运行，与应用直接编写 CUDA kernel 是不同开发路线。

| 实现 | GPU 编程路线 | 网格与粒子存储 | Kernel 粒度与组织 |
| --- | --- | --- | --- |
| Gladkov 2012 | 直接 CUDA | 规则网格；位置／速度 float4 数组；排序粒子 ID + 单元区间 | 移动按粒子，碰撞一线程一单元；GPU 排序与归约 |
| Goldsworthy 2014 | 直接 CUDA + Thrust | 自适应二维笛卡尔网格；属性按单元重排 | 一 block／单元，shared 复用；碰撞按子单元分给线程 |
| Lo 2014 | 直接 CUDA | 均匀背景网格 + cut-cell；scan 辅助粒子索引 | 移动按粒子，碰撞按单元；TAS／VTS 改善离散与统计 |
| CHAOS 2015／2017 | MPI + CUDA + Thrust + cuRAND | Morton 线性八叉树／森林；按叶重排粒子 | 运动／定位按粒子，碰撞／采样按叶；CPU 构树与分区 |
| SPARTA 2019 | MPI + Kokkos，CUDA 后端 | 分层笛卡尔 owned／ghost；单元粒子表；可分布式表面 | Move／Sort 按粒子，Collide 按单元；可周期性物理重排 |
| Li 2022 | MPI + OpenACC + Unified Memory | 非结构网格，具体单元类型／属性布局未披露；动态结构体 | GPU 运动／碰撞；CPU 排序／采样；准确线程映射未披露 |
| Comet 2024／2025 | MPI + Kokkos + Omega_h + PUMIPic | 三角形／四面体网格；SCS 格粒子组织、PICpart buffer | 2024 代码：移动按粒子，碰撞按单元；2025 未重新给出逐 thread 映射 |

详细证据及取舍见报告的[框架](docs/GPU_DSMC_COMPARISON.md#frameworks)、[流程](docs/GPU_DSMC_COMPARISON.md#workflow)、[Kernel](docs/GPU_DSMC_COMPARISON.md#kernels)与[存储](docs/GPU_DSMC_COMPARISON.md#storage)章节。

## 每篇论文：网格类型、每个 thread 对应什么

**“碰撞阶段一线程一个粒子”需要修正：多数已明确披露的 DSMC 实现是一线程处理一个单元／叶节点内的碰撞。**下面将每篇论文单列；Li 的 CPU／GPU 路线分开列，共 11 条记录。详细页码、代码及其他算子的映射见[专表](docs/THREAD_GRID_MAPPING.md)。

| 论文／代码版本 | 编程路线 | 网格类型 | 运动阶段：thread 对应对象 | 气相碰撞阶段：thread 对应对象 |
| --- | --- | --- | --- | --- |
| Gladkov 2012 | CUDA | 结构：三维规则网格 | 1 个粒子 | 1 个单元，内部顺序处理候选对 |
| Goldsworthy 2014 | CUDA + Thrust | 自适应笛卡尔树形：二维递归四分 | 本单元内若干粒子 | 1 个碰撞子单元；外层 1 block／DSMC 单元 |
| Lo 2014 | CUDA | 结构背景网格 + cut-cell | 多个粒子，原文 `Np/Nthread + 1` | 1 个单元内的全部碰撞；TAS 不改变这一映射 |
| CHAOS 2015 | MPI + CUDA | 八叉树自适应笛卡尔划分 | 按粒子；定位明确 1 thread／粒子 | 1 个叶节点 |
| CHAOS 2017 | MPI + CUDA | 八叉树森林自适应笛卡尔划分 | 1 个粒子；有附录代码 | 1 个实际叶节点 |
| CHAOS PIC–DSMC 2018 | MPI + CUDA + cuBLAS | 两套八叉树森林：C-FOT／E-FOT | 定位为 1 个带电粒子；推进映射未单列 | 引用前作，本文未重新展开；另明确电荷密度／电场按叶节点计算 |
| SPARTA 2019 | MPI + Kokkos，CUDA 后端 | 分层自适应笛卡尔，不限八叉树 | 1 个粒子 | 1 个网格单元 |
| Li 2022：GPU | MPI + OpenACC | 非结构；具体单元形状未披露 | 正文给出 1 thread／分子的描述；底层配置未披露 | 详细映射未披露，不能套用“一线程一单元” |
| Li 2022：CPU | MPI + OpenMP | 非结构；同上 | CPU 线程分担循环；具体任务划分未披露 | 具体任务划分未披露；不是 GPU thread |
| Comet 2024 | MPI + Kokkos 等 | 非结构三角形（二维） | 每个逻辑迭代 1 个粒子槽位，检查 mask | 每个逻辑迭代 1 个单元；内部顺序处理候选对 |
| Comet-3D 2025 | MPI + Kokkos 等 | 非结构四面体（三维）；支持二维三角形 | 延续前作框架，本文未重新给出逐 thread 代码 | 非弹性碰撞有 profiling，但逐 thread 映射未重新披露 |

网格采用“规则结构、树形／层级自适应笛卡尔、一般非结构”三类说明，避免将非均匀八叉树误写成规则数组网格，或与四面体体网格混为一谈。**网格划分、Morton 线性存储、粒子重排和线程映射是不同层面。**

## 原文伪代码与代码：线程分配的依据

需要同时查看并行入口、线程索引和内层循环。**“一次碰撞更新两个粒子”不等于“一线程一个粒子对”。** 以下链接直接跳到原图及解读，材料类型不混用。

| 论文 | 原文证据 | 说明的线程分配 |
| --- | --- | --- |
| [CHAOS 2017](docs/THREAD_MAPPING_EVIDENCE.md#chaos2017) | Appendix A 移动代码，PDF p.16；Algorithm 1 定位伪代码，p.6；碰撞正文，p.7 | 移动 `tid → 粒子`；定位也是粒子级；碰撞改为 `thread → 叶节点` |
| [Comet 2024](docs/THREAD_MAPPING_EVIDENCE.md#comet2024) | Listing 1，PDF p.4；Listing 2，pp.6–7 | 移动按粒子槽位 `pid`；碰撞按单元 `ent`，内部普通 `for` 顺序处理候选对 |
| [Gladkov 2012](docs/THREAD_MAPPING_EVIDENCE.md#gladkov2012) | Algorithm 2，PDF p.4，配合 §5.5 p.7、§5.9 p.10 | 移动一线程一粒子；碰撞一线程一单元，内部循环选对 |
| [Goldsworthy 2014](docs/THREAD_MAPPING_EVIDENCE.md#goldsworthy2014) | §3 算法步骤及 Fig.2，PDF pp.3–4 | 一 block／单元；移动每线程若干粒子；碰撞一线程／子单元 |
| [SPARTA 2019](docs/THREAD_MAPPING_EVIDENCE.md#sparta2019) | §2.8 正文，PDF p.13 | Move／Sort 一线程一粒子，Collide 一线程一网格单元 |
| [Lo 2014](docs/THREAD_MAPPING_EVIDENCE.md#lo2014) | §2.2 正文，PDF p.2 | 移动每线程多个粒子；单元内碰撞由单个线程处理 |

<details>
<summary>查看原文伪代码示例：Gladkov 2012 Algorithm 2</summary>

![Gladkov 2012 Algorithm 2：单元内候选碰撞循环](docs/assets/thread-evidence/gladkov2012_algorithm2_collision.png)

算法第 2 行定义单元内粒子数，第 4 行开始候选碰撞循环，第 5–6 行选两个粒子。**这段伪代码本身没有线程配置**，必须结合 [§5.9 原文](docs/THREAD_MAPPING_EVIDENCE.md#gladkov2012)“一个线程处理一个单元内碰撞”的说明，才能支撑碰撞线程映射。原图来自 [Gladkov 2012，PDF p.4](papers/Graphics_processing_unit_based_direct_simulation_Monte_Carlo.pdf)，[DOI](https://doi.org/10.1177/0037549711418787)。

</details>

## 单卡、多卡和规模：先明确比较基准

| 实现／测试 | 网格／粒子及 GPU 规模 | 文献性能摘要 | 基线与限制 |
| --- | --- | --- | --- |
| Gladkov 2012 | 32,768 格；约 13.1–104.9 万粒子；单 C2050 | 200,000 步约 154.1–966.1 s | 另一个配置正文报告最高约 65× 对 CPU；不能把两组结果拼接 |
| Goldsworthy 2014 | 单 GPU；自适应单元局部容量约 120 粒子 | 当前笔记未收录完整基准数字 | 多 GPU 仅为展望；局部容量不是全域粒子规模 |
| Lo 2014 | 1000 万／3000 万粒子；单 K20 | 对 CPU 单核约 29.67×／31.59× | 方腔速度测试；GTX590 的 3000 万粒子测试显存不足 |
| CHAOS 2015 | 数百万粒子；1→8 K20 | 8／1 卡约 3–6×；派生效率 37.5%–75% | 四种算例分别统计，非统一最高值 |
| CHAOS 2017 | 外流约 212 万叶、1 亿粒子；2→16 K20 | 16 卡改权重后效率约 55%→65% | 相对 2 卡；另有 8→128 卡、2160 万→3.363 亿粒子弱扩展 |
| SPARTA 2019 | 单 V100、3276.8 万粒子；多卡图至 2048 V100 | 单卡约 605 M 粒子步／s | Fig.5 读图；同规模约为 32 核 Haswell 节点 4.3×；不是 CPU 单核基线 |
| Li 2022 | 约 700 万格、1.4 亿粒子；1→8 V100／A100 | 8 卡相对单卡约 4.28×／3.79×；效率约 53.5%／47.4% | 由 Fig.9 CPU 加速比重算；8 A100 的 32.04× 是对 CPU 单核 |
| Comet 2025 强扩展 | 二维 5 亿／三维 3 亿粒子；4→64 GPU | 相对 4 卡约 10.8–11.0×／8.3–8.5×；效率约 68%／52% | 原图重新归一化的近似结果，没有单卡实测基准 |
| Comet 2024／2025 弱扩展 | 固定约 25 万三角格／537 万四面体格；16／64→1920 GPU | 末点时间保持率约 85%／90% | group 弱扩展，基准不同；总粒子数未逐点充分报告 |

上表用于检索各自实验结果，不用于跨框架排名。完整硬件、规模、公式、来源和原文矛盾见[性能与规模](docs/GPU_DSMC_COMPARISON.md#performance)。

## 显存、随机数、负载与通信

| 关注点 | 当前可以得出的结论 |
| --- | --- |
| 网格和粒子存储是否不同？ | 是。网格管理拓扑、几何、归属与统计，粒子管理物理状态；通过索引段、单元粒子表或 SCS 关联。AoS／SoA／AoSoA／SCS 不能混称。 |
| 是否动态存储？ | Goldsworthy／CHAOS／SPARTA／Comet 有不同程度的网格或粒子动态变化；Li 使用统一内存管理动态结构。动态变化、数组扩容与 rebuild 需分别判断。 |
| 是否处理显存不足？ | Lo 有明确 OOM 个案；SPARTA 描述容量扩展和碰撞重试；其他材料不足以确认完整恢复策略。统一内存、域分解及 shared 容量限制都不自动等于解决全卡 OOM。 |
| 能否比较显存消耗？ | 不能给出实测 GB 排名。SPARTA 有粗略字节估算，其他多为结构信息；Comet 的 Memory 40.04% 是吞吐指标，不是显存容量占比。 |
| 随机数怎样处理？ | Gladkov 用 MT／Hybrid Tausworthe；Goldsworthy、CHAOS 用 cuRAND；Li 用设备端 MT19937-64；Comet 使用状态池；具体发生器与跨 rank 流策略仍有缺口。 |
| 负载优化有哪些？ | Goldsworthy 控制单元粒子量；CHAOS 2017 用粒子／碰撞／几何权重；SPARTA 用加权 RCB；Comet 用 domain／group 分担。Li 的动态均衡列为未来方向。 |
| 多卡通信优化有哪些？ | CHAOS 主机中转＋非阻塞 MPI；SPARTA ghost 本地追踪＋批量迁移；Li 打包和进程内缓冲；Comet PICpart buffer＋迁移／重建。不要据此统一标成 GPUDirect。 |
| Kernel 如何高效改写？ | 按瓶颈评估困难粒子工作队列、count／scan／scatter、轻重单元分组、属性重排、局部归约和通信覆盖；碰撞共享粒子写依赖必须保留。 |

进一步阅读：[动态存储与显存](docs/GPU_DSMC_COMPARISON.md#memory) · [随机数](docs/GPU_DSMC_COMPARISON.md#rng) · [负载与通信](docs/GPU_DSMC_COMPARISON.md#communication) · [Kernel 改写建议](docs/GPU_DSMC_COMPARISON.md#optimization) · [统一评测规范](docs/GPU_DSMC_COMPARISON.md#benchmark)。

## 逐篇阅读与原始证据

[查看 notes 笔记目录](notes/README.md)：Comet 2D/3D 已与其他阅读笔记统一管理。

| 笔记 | 主要内容 |
| --- | --- |
| [Gladkov 等（2012）：GPU DSMC 并行设计](notes/Gladkov_2012_GPU_DSMC_Parallel_Reading_Notes.md) | 线程分工、索引与随机访存、并行随机数和统计归约；含运行时间重绘、每步成本与吞吐量分析、加速与精度的证据边界，以及 10 道自测题 |
| [Plimpton 等（2019）：SPARTA 大规模并行 DSMC](notes/SPARTA_2019_Petaflop_DSMC_Reading_Notes.md) | MPI + Kokkos、加权 RCB、ghost 与粒子迁移、分布式表面、时间步流程图，以及单节点／GPU 性能重绘和强扩展分析 |
| [Li 等（2022）：非结构 DSMC 大规模并行加速](notes/Li_2022_Unstructured_DSMC_Reading_Notes.md) | MPI 通信优化、MPI + OpenMP / OpenACC、统一内存与设备端随机数；含 8 张原文结果与性能图、网格信息核查、多 GPU 效率及图文一致性分析 |
| [Goldsworthy（2014）：GPU–CUDA DSMC](notes/DSMC_GPU_CUDA_Reading_Notes.md) | 按单元并行、共享内存、自适应网格、碰撞子单元、Thrust 索引与排序，以及论文提出的多 GPU 扩展思路 |
| [Lo 等（2014）：单 GPU cut-cell DSMC](notes/Lo_2014_CutCell_GPU_DSMC_Reading_Notes.md) · [论文 PDF](papers/Development%20of%20parallel%20direct%20simulation%20Monte%20Carlo%20method.pdf) | 总体流程与 CUDA 线程分工、切割单元、TAS 与 VTS，以及 6 张原文图表中的 GPU 加速、碰撞质量和表面量对比 |
| [Jambunathan & Levin（2015）：CHAOS 八叉树 DSMC](notes/CHAOS_Octree_DSMC_Reading_Notes.md) · [论文 PDF](papers/A%20Hybrid%20CPU-GPU%20Parallel%20Octree%20Direct%20Simulation.pdf) | Morton 编码与自适应叶结点定位、Thrust 排序、MPI–CUDA 混合并行、复杂几何处理，以及四组算例的结果图和性能对比 |
| [Jambunathan & Levin（2017）：MPI–CUDA 八叉树与多孔介质](notes/CHAOS_2017_MPI_CUDA_Porous_Media_Reading_Notes.md) · [论文 PDF](papers/Advanced%20parallelization%20strategies%20using%20hybrid%20MPI-CUDA%20octree%20DSMC%20method%20for%20modeling%20flow%20through%20porous%20media.pdf) | 全局流程图、Morton 定位表、叶节点加权分区、GPU 线程分工、7 张原文图中的算法与性能分析，以及 10 道自测题 |
| [Comet 2D/3D：GPU 实现与强弱扩展分析](notes/Comet_2024_2025_GPU_DSMC_Reading_Notes.md) | 二维与三维框架、网格及粒子组织、跨进程迁移、强弱扩展和性能瓶颈 |

各篇笔记保留原文出处与证据边界，区分论文实际实现、作者展望和额外的实现说明。
