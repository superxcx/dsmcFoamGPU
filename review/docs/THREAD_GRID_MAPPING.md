# 每篇论文／代码的网格类型与 GPU thread 工作对象

更新：2026-11-25。依据 `papers/` 中新导入的 **10 篇论文全文**，逐一核查与网格、线程映射有关的方法章节、算法和代码；代码级核查限于论文 Listing／附录及仓库已有的 Comet 节选，没有核查各求解器当前开发分支。

[返回首页](../README.md) · [综合分析报告](GPU_DSMC_COMPARISON.md) · [原论文目录](../papers/README.md) · [表格 CSV](data/thread_grid_mapping.csv)

新增 **[原文伪代码、代码与线程分配证据](THREAD_MAPPING_EVIDENCE.md)**：6 篇论文的 13 处原文裁剪，分别标明材料类型、PDF 页码、关键行与证据边界。

**给学长汇报时应先修正：**多数明确披露映射的实现，运动按粒子分配工作，碰撞则让一个线程负责**一个单元／叶节点内的一组碰撞任务**，在该线程内依次选对、判断和更新两粒子。不是“碰撞时一个线程处理一个粒子”，也不是“一线程只算一次碰撞”。Goldsworthy 的碰撞映射到子单元，是单独一种设计。

## 1. 汇总表：网格类型 × 每个 thread 对应什么

表中“一线程一个对象”描述该算子的工作映射，不保证每个对象永久绑定同一个线程，也不表示所有启动线程同时驻留。对库接口另标“逻辑迭代”，具体硬件映射以实现和后端为准。**NR 表示本文未充分披露，不能按同类软件补齐。**

| 论文／代码版本 | 编程路线 | 网格类型：结构／非结构及具体形式 | 运动：每个 thread 对应什么 | 气相碰撞：每个 thread 对应什么 | 依据与位置（PDF 页序） |
| --- | --- | --- | --- | --- | --- |
| Gladkov 2012 [G12] | CUDA | **结构网格**：三维规则 DSMC 网格；另有规则几何检索网格 | **1 个粒子**；运动与简单边界在同一 kernel | **1 个 DSMC 单元**；线程内循环执行候选碰撞对 | 正文 §5.5 p.7；§5.9 pp.9–10、Fig.16；网格见 §5.1–5.2 |
| Goldsworthy 2014 [G14] | CUDA + Thrust | **自适应笛卡尔树形网格**：二维矩形基格递归四分／合并；单元内另划碰撞子单元 | **本 block 所属单元内的若干粒子**；不是始终一线程一粒子 | **1 个碰撞子单元**；外层 **1 block／DSMC 单元**，文中主要配置 64 threads／block | 正文 §2–3 pp.2–4；Fig.2 p.3；网格 §3.1 p.4 |
| Lo 2014 [L14] | CUDA | **结构背景网格 + cut-cell**：均匀笛卡尔背景，边界单元被固体切割；TAS 子单元用于选对 | **多个粒子**；原文按每线程 `Np/Nthread + 1` 描述工作量 | **1 个单元内的全部粒子碰撞**；TAS 不等于一个子单元一个 thread | 正文 §2.2 p.2；网格 §2.3 pp.2–3、Fig.2 p.4 |
| CHAOS 2015 [C15] | MPI + CUDA + Thrust | **八叉树自适应笛卡尔划分**，树形网格单列；Morton 线性叶数组，不是三角形／四面体体网格 | 运动／气固检测按**粒子**分配；定位明确 **1 thread／粒子** | **1 个叶节点**；在线程内处理该叶粒子对 | 正文 §II.A–C pp.3–5；§II.E–F p.6 |
| CHAOS 2017 [C17] | MPI + CUDA + Thrust | **八叉树森林自适应笛卡尔划分**；实际叶节点为碰撞单元 | **1 个粒子**；附录 A 代码按 `tid` 访问粒子 | **1 个实际叶节点**；处理该叶节点内碰撞 | §2.3 p.5、Algorithm 1 p.6；§2.4 p.7；Appendix A p.16 |
| CHAOS PIC–DSMC 2018 [C18] | MPI + CUDA + cuBLAS | **两套独立八叉树森林**：C-FOT 按碰撞平均自由程，E-FOT 按德拜长度且加 2:1 约束 | 明确 **1 thread／带电粒子做定位**；位置／速度用 leapfrog 推进，但推进 kernel 的逐 thread 配置 NR | DSMC 基于 C-FOT、引用前作；**本文未重新展开碰撞 thread 映射**；本文羽流结果为无碰撞 PIC | §2.1–2.2 pp.3–5；§2.4.1 p.7；§2.4.2 p.9；结果范围见 p.3 |
| SPARTA 2019 [S19] | MPI + Kokkos；GPU 用 CUDA 后端 | **分层自适应笛卡尔网格**；各层规则子网格，细分数可配置，不限于八叉树 | **1 个粒子**；论文明确说明 | **1 个网格单元**；论文明确说明 | 网格 §2 pp.3–4；线程 §2.8 pp.13–14 |
| Li 2022：GPU 路线 [L22] | MPI + OpenACC | **非结构网格**；具体四面体／六面体／混合单元 NR | 正文提出 **1 thread／分子** 的粒子级并行；未给 gang／worker／vector 或 kernel 配置 | 同段涉及运动和碰撞，但**未展开碰撞按粒子、单元还是粒子对调度**；只说明私有变量／归约 | §3.2.3 pp.3–4；不能把概括性一句当成完整碰撞 kernel 代码 |
| Li 2022：CPU 路线 [L22] | MPI + OpenMP | 与 GPU 路线同为**非结构网格** | **CPU OpenMP 线程**分担并行循环；精确迭代对象／每线程任务数 NR | 精确映射 NR；已说明线程私有数组和归约 | §2.2.2 p.3；不是 GPU kernel 线程，不与 CUDA thread 等同 |
| Comet 2024 [P1] | MPI + Kokkos + Omega_h + PUMIPic | **非结构三角形网格**（二维）；粒子用 SCS 等独立结构组织 | **每个逻辑迭代对应 1 个粒子槽位 `pid`**，`mask` 为真才计算；正文说明不同粒子可由不同 GPU thread 处理 | **每个逻辑迭代对应 1 个三角单元 `ent`**；内部 `for` 顺序处理候选粒子对；不同单元可由不同 GPU thread 处理 | Listing 1 pp.3–4；Listing 2 pp.6–7；已有代码节选已核查 |
| Comet-3D 2025 [P2] | 延续 MPI + Kokkos + Omega_h + PUMIPic | **非结构四面体网格**（三维），同时保留二维三角形算例 | 延续前作框架；**本文未重新给出逐 thread 的移动代码／配置** | 本文有非弹性碰撞 profiling，但**未重新给出逐 thread 映射**；2024 弹性 Listing 不能代表 2025 全部模型 | 网格 p.1、§II pp.2–4；性能 §IV.C pp.15–17；线程证据须回溯前作 |

同一篇 Li 2022 分成 CPU／GPU 两行，因此表中是 **10 篇论文、11 条实现记录**。同一系列不同年份也单独列出，避免把新旧版本的代码混为一谈。

## 2. 为什么不能把所有网格硬分成“规则结构”与“四面体非结构”？

| 分类 | 本次论文 | 汇报时的准确说法 |
| --- | --- | --- |
| 规则结构网格 | Gladkov；Lo 的背景网格 | 规则笛卡尔网格。Lo 必须补充 cut-cell，因为切割后流体部分的形状和体积并不规则。 |
| 笛卡尔树形／层级自适应网格 | Goldsworthy；CHAOS 2015／2017／2018；SPARTA | 从笛卡尔单元递归细分，整体有非均匀层级和不规则邻接，不能当成单一规则数组拓扑。表中单列，保留原文具体结构，不强行等同于一般体拟合非结构网格。 |
| 一般非结构网格 | Li；Comet | Li 未给单元形状；Comet 二维三角形、三维四面体明确。不能由 Li 的表面图推断内部体网格类型。 |

这是为避免歧义采用的汇报分类，**不是声称树形网格在所有文献术语中都只能归于同一种大类**。若只写“结构／非结构”，会丢失对 GPU 访问方式很重要的层级、邻接和定位信息。

还需把 **DSMC 碰撞网格** 与 **固体表面三角面片** 分开：CHAOS 的壁面用了三角面片，不代表其气体体空间使用四面体网格。Morton 编码是树节点的编码与排序方法；叶节点线性存储和粒子按叶 ID 重排也不是同一个操作。[C15]、[C17]

## 3. 拆到各个算子后，一个 thread 对应的对象会变化

| 论文 | 算子 | 已明确的工作映射 | 原文位置／不能补写的细节 |
| --- | --- | --- | --- |
| G12 | 初始化 | block 对应 x、y 单元位置；线程处理粒子；block 沿 z 逐单元处理 | §5.4 pp.6–7；不要套用到碰撞 kernel |
| G12 | 计算 cellID | 1 thread 处理 **1 个或多个粒子** | §5.8 p.8；示例 256 blocks × 128 threads |
| G12 | 建立单元 start/end | 线程读取排序后当前粒子的 cellID，与前项比较 | §5.8 p.9；radix sort 本身是另一个库算法 |
| G12 | 碰撞 | 1 thread／单元，内部顺序选对和碰撞 | §5.9 pp.9–10；示例 `Nx*Ny` blocks、每 block `Nz` threads |
| G12 | 采样／归约 | 按单元保存统计并在 GPU 归约；独立采样 kernel 存在 | §5.10 p.10；不能仅由“按单元存统计”断言采样 kernel 一线程一单元 |
| G14 | global ↔ shared 搬运 | block 内每线程搬运若干粒子 | §3 pp.3–4；同格属性预先排序 |
| G14 | 碰撞 | 1 thread／碰撞子单元；1 block／DSMC 单元 | §3 第 3 项、Fig.2 p.3 |
| G14 | 采样 | 每线程累计若干粒子样本，用 atomicAdd 更新单元量 | §3 第 4 项 p.3；不能改写为采样一线程一格 |
| G14 | 化学反应 | 可按反应种类或解离／复合事件分配 thread | §3 第 7 项 p.4；具体反应算例又可用单线程处理事件（p.7），不是普适固定映射 |
| G14 | 宏观状态计算 | 由少量线程，甚至单线程处理 | §3 p.4；同一 block 不同阶段的活跃线程数可不同 |
| L14 | 运动 | 1 thread 追踪多个粒子 | §2.2 p.2；`Np/Nthread + 1` 为论文分配方式 |
| L14 | 索引／采样 | scanLargeArray 辅助索引；shared 暂存采样 | §2.2 p.2；准确逐 thread 映射 NR，不能从库函数名推出 |
| C15／C17 | 运动／气固检测／定位 | 按粒子分配；C17 运动和定位明确 1 thread／粒子 | C15 pp.4–5；C17 pp.5–6、Appendix A |
| C15／C17 | 气体体积估计 | 1 thread／**用于气固判定的体积子单元** | C15 p.6；C17 pp.6–7；该子单元不是粒子，也不是碰撞线程任务 |
| C15／C17 | 粒子间碰撞 | 1 thread／实际叶节点 | C15 p.6；C17 p.7 |
| C15／C17 | 宏观量采样 | 1 thread／实际叶节点 | C15 §II.F p.6；C17 §2.4 p.7 |
| C17 | 随机状态初始化 | 1 个有效 thread／叶节点 RNG 状态 | Appendix B p.17；`curand_init(seed, tid, 0, &RandStates[tid])` |
| C18 | 粒子映射至 E-FOT | 1 thread／带电粒子（离子或电子） | §2.4.1 p.7 |
| C18 | 计算单元电荷密度 | 1 thread／E-FOT 叶节点 | §2.4.1 p.7；与上一行是两个不同工作阶段 |
| C18 | 电势 PCG／SpMV | 方程和矩阵行对应叶节点；GPU 对本地子域并行计算 | §2.4.2 pp.8–9；未充分给出一行究竟对应单 thread 还是协作线程组，不强填 |
| C18 | 向量点积 | 调用 cuBLAS `cublasDdot`；跨进程用 MPI_AllReduce | Algorithm 1、Appendix B；库内部 thread 布局 NR |
| C18 | 电场梯度 | 1 thread／E-FOT 叶节点 | §2.4.2 p.9；邻居电势在先前 PCG 过程中交换 |
| S19 | Move | 1 thread／粒子 | §2.8 pp.13–14 |
| S19 | Sort：建立单元粒子表 | 1 thread／粒子，用原子更新单元索引和计数 | §2.8 p.13；不同于“每线程独立完成一次排序” |
| S19 | Collide | 1 thread／网格单元 | §2.8 p.13；读取单元粒子表的一行／列 |
| L22 | GPU 运动／碰撞 | 运动给出粒子级并行描述；碰撞详细映射 NR | §3.2.3 pp.3–4；壁面原子和私有变量归约不等于完整任务分配说明 |
| P1 | 移动 | 每个 lambda 调用对应 `pid` 槽位，`mask` 控制有效性 | Listing 1 p.4；并非每次调用必然处理一个有效粒子 |
| P1 | 选对 | 独立函数，使用类似 parallel_for | §III.D p.6；未给出完整选对函数，确切内部任务安排 NR |
| P1 | 执行碰撞 | lambda 外层 `ent` 是单元；内部 `for` 遍历候选 ID，步长 2 | Listing 2 pp.6–7；不能把内部循环当成已并行的“一线程一碰撞对” |
| P2 | 非弹性碰撞 profiling | 给出性能统计，但未给每 thread 工作对象及 block 配置 | §IV.C pp.15–17；profiling 图不能替代映射证据 |

## 4. 两处能直接用代码说明的映射

完整原图与更多材料见[原文证据页](THREAD_MAPPING_EVIDENCE.md)：[CHAOS 附录与 Algorithm 1](THREAD_MAPPING_EVIDENCE.md#chaos2017)、[Comet 两个 Listing](THREAD_MAPPING_EVIDENCE.md#comet2024)、[Gladkov Algorithm 2 与线程配置](THREAD_MAPPING_EVIDENCE.md#gladkov2012)、[Goldsworthy 算法步骤及图](THREAD_MAPPING_EVIDENCE.md#goldsworthy2014)，另附 SPARTA 和 Lo 的正文截图。下面保留便于快速阅读的代码摘要。

### CHAOS 2017：通过 tid 直接访问一个粒子

附录 A（PDF p.16）中，线程展开成 `tid`，然后在 `tid < N_particles` 时执行以下逻辑。下面只摘录位置更新，省略启动配置及类型声明：

```cpp
pos[tid].x[0] += vel[tid].x[0] * timestep;
pos[tid].x[1] += vel[tid].x[1] * timestep;
pos[tid].x[2] += vel[tid].x[2] * timestep;
```

因此，这个 movement 示例是 **1 个有效线程 → 1 个粒子的三个坐标**，不是一个线程对应一个坐标分量。附录示例设置 256 threads／block；block 数向上覆盖粒子数，越界线程由条件排除。示例注释和声明使用 `n_threads`，网格表达式出现 `k_threads`，名称不一致；它是说明映射的节选，不宜当作已可独立编译的完整工程。[C17]

### Comet 2024：外层按单元，内层顺序碰撞

已有代码文件：[移动节选](../notes/code/comet-2024-2025/movement_excerpt.cpp) · [碰撞节选](../notes/code/comet-2024-2025/elastic_collision_excerpt.cpp)。

下面是依据 Listing 2 简化的结构示意，不是补写作者缺失函数：

```cpp
auto collision = LAMBDA(int ent) {          // 一次逻辑任务：一个网格单元
    for (int i = 0; i < max_pair; i += 2) { // 本单元内部普通顺序循环
        // 读取 pid1、pid2，接受判定，更新两个粒子速度
    }
};
parallel_for(number_of_cells, collision);
```

正文明确说明不同网格单元的碰撞可以由不同 GPU 硬件线程执行。源码节选确认的是**单元级外层任务与内部顺序循环**；未披露 Kokkos／Omega_h 后端完整配置，不能追加“每 block 固定多少单元”等细节。[P1]

## 5. 可直接发给学长的表述

> 学长，我按每篇论文把网格类型和各阶段的 thread 映射分开整理了。之前“碰撞阶段一线程一个粒子”的表述不准确：Gladkov、Lo、CHAOS 的已披露 DSMC 实现以及 SPARTA，主要是一线程处理一个单元或叶节点内的碰撞；Goldsworthy 是一 block 负责一个单元、碰撞时一线程负责一个子单元。运动通常按粒子分配，但 Lo、Goldsworthy 也有一线程处理多个粒子的情况。Comet 2024 的代码是移动按粒子槽位、碰撞按单元展开；Li 和 Comet 2025 没有充分披露的细节已标出来。网格方面也不全是八叉树：有规则笛卡尔、cut-cell、层级自适应笛卡尔，以及 Comet 的三角形／四面体非结构网格。表里补了对应章节、PDF 页码和代码依据。

## 6. 原论文与页码

以下均链接到当前 `papers/` 中的原始文件。页码采用 **PDF 从 1 开始的页序**；刊物印刷页码可分别换算：G12 加 679，G14 加 57，L14 加 113，C17 加 69，C18 加 570。其他论文沿用其 PDF 页序。

| 编号 | 论文／本地全文 | 页数 | 本次核查重点 |
| --- | --- | ---: | --- |
| G12 | [Gladkov et al. (2012)](../papers/Graphics_processing_unit_based_direct_simulation_Monte_Carlo.pdf) · [DOI](https://doi.org/10.1177/0037549711418787) | 14 | §5.1–5.2 pp.4–5；§5.4–5.10 pp.6–10 |
| G14 | [Goldsworthy (2014)](../papers/A%20GPU%E2%80%93CUDA%20based%20direct%20simulation%20Monte%20Carlo%20algorithm%20for%20real%20gas.pdf) · [DOI](https://doi.org/10.1016/j.compfluid.2014.01.033) | 11 | §2–3 pp.2–4；Fig.2 p.3；§5 pp.9–10 |
| L14 | [Lo et al. (2014)](../papers/Development%20of%20parallel%20direct%20simulation%20Monte%20Carlo%20method.pdf) · [DOI](https://doi.org/10.1016/j.compfluid.2014.06.003) | 12 | §2.2 p.2；§2.3 pp.2–3；Fig.2 p.4 |
| C15 | [CHAOS / Jambunathan & Levin (2015)](../papers/A%20Hybrid%20CPU-GPU%20Parallel%20Octree%20Direct%20Simulation.pdf) · [DOI](https://doi.org/10.2514/6.2015-3057) | 18 | §II.A–F pp.3–6 |
| C17 | [CHAOS / Jambunathan & Levin (2017)](../papers/Advanced%20parallelization%20strategies%20using%20hybrid%20MPI-CUDA%20octree%20DSMC%20method%20for%20modeling%20flow%20through%20porous%20media.pdf) · [DOI](https://doi.org/10.1016/j.compfluid.2017.02.020) | 18 | §2 pp.3–7；Appendices A/B pp.16–17 |
| C18 | [CHAOS PIC–DSMC / Jambunathan & Levin (2018)](../papers/An%20octree-based%20PIC-DSMC%20code%20for%20modeling%20of%20electron%20kinetic%20properties%20in%20a%20plasma%20plume%20using%20MPI-CUDA%20parallelization.pdf) · [DOI](https://doi.org/10.1016/j.jcp.2018.07.005) | 34 | §2 pp.3–9；Algorithm 1 p.9；Appendices A/B pp.31–32 |
| S19 | [SPARTA / Plimpton et al. (2019)](../papers/Direct%20Simulation%20Monte%20Carlo%20on%20petaflop%20supercomputers%20and%20beyond.pdf) · [DOI](https://doi.org/10.1063/1.5108534) | 27 | §2 pp.3–4；§2.8 pp.13–14 |
| L22 | [Li et al. (2022)](../papers/Massively%20parallel%20acceleration%20of%20unstructured%20DSMCcomputing.pdf) · [DOI](https://doi.org/10.1145/3560442.3560443) | 6 | §2.2.2 p.3；§3.2.3 pp.3–4 |
| P1 | [Comet / Zhang (2024)](../papers/zhang-2024.pdf) · [DOI](https://doi.org/10.2514/6.2024-3951) | 12 | pp.2–4；Listing 1 p.4；Listing 2 pp.6–7 |
| P2 | [Comet-3D / Zhang (2025)](../papers/zhang-2025-comet-3d-gpu-accelerated-three-dimensional-direct-simulation-monte-carlo-code-using-unstructured-mesh.pdf) · [DOI](https://doi.org/10.2514/6.2025-1532) | 19 | p.1；§II pp.2–4；§IV.C pp.15–17 |

[G12]: ../papers/Graphics_processing_unit_based_direct_simulation_Monte_Carlo.pdf
[G14]: ../papers/A%20GPU%E2%80%93CUDA%20based%20direct%20simulation%20Monte%20Carlo%20algorithm%20for%20real%20gas.pdf
[L14]: ../papers/Development%20of%20parallel%20direct%20simulation%20Monte%20Carlo%20method.pdf
[C15]: ../papers/A%20Hybrid%20CPU-GPU%20Parallel%20Octree%20Direct%20Simulation.pdf
[C17]: ../papers/Advanced%20parallelization%20strategies%20using%20hybrid%20MPI-CUDA%20octree%20DSMC%20method%20for%20modeling%20flow%20through%20porous%20media.pdf
[C18]: ../papers/An%20octree-based%20PIC-DSMC%20code%20for%20modeling%20of%20electron%20kinetic%20properties%20in%20a%20plasma%20plume%20using%20MPI-CUDA%20parallelization.pdf
[S19]: ../papers/Direct%20Simulation%20Monte%20Carlo%20on%20petaflop%20supercomputers%20and%20beyond.pdf
[L22]: ../papers/Massively%20parallel%20acceleration%20of%20unstructured%20DSMCcomputing.pdf
[P1]: ../papers/zhang-2024.pdf
[P2]: ../papers/zhang-2025-comet-3d-gpu-accelerated-three-dimensional-direct-simulation-monte-carlo-code-using-unstructured-mesh.pdf
