# 用原文伪代码、代码与算法图核查线程分配

更新：2026-11-25。配套[逐篇网格与线程表](THREAD_GRID_MAPPING.md) · [返回首页](../README.md)。本页选取 6 篇论文的 13 处原文裁剪，说明移动与气相碰撞阶段如何分配工作。所有页码均为 **PDF 从 1 开始的页序**。

**最有力的依据是“并行入口／线程索引 + 数据访问对象 + 内层循环”一起看。** 只看到两个粒子发生碰撞，不能推出一个 thread 对应一个粒子或一对粒子。本页支撑的是论文所描述的实现；没有用这些节选独立运行或核验求解器当前版本。

## 证据索引

| 论文 | 原文材料与位置 | 移动阶段的结论 | 碰撞阶段的结论 |
| --- | --- | --- | --- |
| [CHAOS 2017](#chaos2017) | Appendix A，p.16；Algorithm 1，p.6；§2.4，p.7 | CUDA `tid` 索引一个粒子；Algorithm 1 另证实粒子定位映射 | 正文明示一 thread／实际叶节点；本页没有原文碰撞 kernel 代码 |
| [Comet 2024](#comet2024) | Listing 1，p.4；Listing 2，pp.6–7，及相邻说明 | 外层逻辑任务是粒子槽位 `pid`，检查 `mask` | 外层逻辑任务是单元 `ent`，内部顺序遍历候选对；正文说明不同单元由不同 GPU thread 处理 |
| [Gladkov 2012](#gladkov2012) | Algorithm 2，p.4；§5.5，p.7；§5.9，p.10 | 正文明示一 thread／粒子 | **算法 2 与 §5.9 合读**：一 thread／单元，内部遍历候选碰撞 |
| [Goldsworthy 2014](#goldsworthy2014) | §3 步骤 1–4、Fig.2，p.3；步骤 8，p.4 | 一 thread 处理本单元内若干粒子 | 一 block／DSMC 单元；一 thread／碰撞子单元 |
| [SPARTA 2019](#sparta2019) | §2.8，p.13，正文原图 | 一 thread／粒子 | 一 thread／网格单元 |
| [Lo 2014](#lo2014) | §2.2，p.2，正文原图 | 原文每 thread 分配 `Np/Nthread + 1` 个粒子 | 一个单元内全部粒子碰撞由单个 thread 处理 |

材料类型分别标为**原文代码、原文伪代码、原文算法步骤／图、原文正文**。带省略注释的代码块是原文关键行摘录；中文解释不是作者代码。没有把正文改写成伪代码后再充当原文证据。

<a id="chaos2017"></a>
## 1. CHAOS 2017：移动看 tid，碰撞看叶节点

来源：[原论文 PDF][C17] · [DOI](https://doi.org/10.1016/j.compfluid.2017.02.020)。网格是八叉树森林自适应笛卡尔划分，实际叶节点承担碰撞单元的角色。

### 原文代码：Appendix A，PDF p.16／印刷 p.85

下面摘录原图第 38–44 行，仅调整空白并保留相邻控制语句：

```cpp
int blockId = blockIdx.x + blockIdx.y * gridDim.x;
int tid = blockId * (blockDim.x * blockDim.y)
        + threadIdx.y * blockDim.x + threadIdx.x;
if (tid < N_particles) {
    pos[tid].x[0] += vel[tid].x[0] * timestep;
    pos[tid].x[1] += vel[tid].x[1] * timestep;
    pos[tid].x[2] += vel[tid].x[2] * timestep;
}
```

这里先将二维 block/grid 编号展开为 `tid`，再用同一个 `tid` 读取粒子速度、更新该粒子的三个坐标。**一个有效线程负责一个粒子，不是一个坐标分量。** 第 26 行给出 256 threads／block；第 40 行排除越界线程，不能把注释中的线程数理解成启动线程总数必然恰好等于粒子数。

![CHAOS 2017 Appendix A：线程索引和粒子位置更新原文](assets/thread-evidence/chaos2017_appendix_a_movement.png)

原文的 `n_threads`／`k_threads` 及启动函数名／定义函数名存在不一致，截图保留原样。这是映射证据，不是已可独立编译的完整工程。

### 原文伪代码：Algorithm 1，PDF p.6／印刷 p.75

第 2–3 行明确按粒子数启动线程，并让 `tid` 处理数组位置 `tid` 的粒子。后续操作查询 octree／叶节点归属。**这个算法证明的是粒子定位／映射阶段；真正的位置推进要看上面的 Appendix A。**

![CHAOS 2017 Algorithm 1：粒子到叶节点的映射伪代码](assets/thread-evidence/chaos2017_algorithm1_mapping.png)

### 碰撞的配套正文：§2.4，PDF p.7／印刷 p.76

本段前两句明确：线程数量按本 GPU 域内叶节点数量确定，每个 CUDA thread 处理分配给它的叶节点内的粒子碰撞。因而碰撞映射是 **thread → 叶节点内的一组碰撞任务**，不能将移动代码的 `tid → particle` 套到碰撞阶段。

![CHAOS 2017 §2.4：一线程对应一叶节点的碰撞说明](assets/thread-evidence/chaos2017_collision_statement.png)

截图同时保留该段的随机数描述；本节只用前两句判定碰撞映射。关于 `curand_init` 参数，应结合 Appendix B 的实际调用核查，详见[随机数分析](GPU_DSMC_COMPARISON.md#rng)。

<a id="comet2024"></a>
## 2. Comet 2024：粒子逻辑迭代与单元逻辑迭代

来源：[原论文 PDF][P1] · [DOI](https://doi.org/10.2514/6.2024-3951)。网格为二维非结构三角形；采用 Kokkos、Omega_h、PUMIPic 等 C++ 库。下面同时保留库级任务索引和正文对 GPU thread 的说明，避免把库调用当作完整 CUDA 启动配置。

### 原文代码：Listing 1，PDF p.4

第 4–6 行的 lambda 接收 `e`、`pid`、`mask`；第 10–11 行用 `pid` 读取坐标和速度，第 13 行执行 `particle_movement(part_one)`；第 16 行通过 `ps::parallel_for(ptcls, ...)` 遍历粒子结构。**一次有效逻辑迭代处理一个粒子槽位，`mask` 为真才计算。** 相邻正文说明不同粒子可由不同 GPU thread 处理。

![Comet 2024 Listing 1：粒子级移动代码及正文](assets/thread-evidence/comet2024_listing1_movement.png)

注意 `e` 是提供给 lambda 的单元信息，不能仅因参数中出现它就把移动误判为单元级任务。该 Listing 没有展示完整结果写回路径，也没有给出 block 大小或槽位与硬件线程的永久绑定关系。

### 原文代码：Listing 2，PDF pp.6–7

下面是原文第 3、6–10、61–62 行的结构性摘录。两处中文省略注释由本仓库添加；其余保留原标识符及普通 `for` 循环：

```cpp
auto elastic_collision = OMEGA_H_LAMBDA(const o::LO ent) {
    // 省略原文第 4–5 行：随机状态与本单元粒子数。
    const o::LO max_pair = int_max_pair[ent];
    const o::LO starting_index = pids_offset[ent];
    for (int i = 0; i < max_pair; i += 2) {
        const o::LO pid1 = pids[starting_index + i];
        const o::LO pid2 = pids[starting_index + i + 1];
        // 省略接受判定、速度更新及其余内部语句；循环结束后归还随机状态。
    }
};
o::parallel_for(mesh->nelems(), elastic_collision, "elastic_collision");
```

| 要看哪一层 | 原文行号 | 能得到的结论 |
| --- | --- | --- |
| 并行入口 | 62 | 遍历的是 `mesh->nelems()`，即网格单元数 |
| 外层任务索引 | 3、5–7 | `ent` 用来读取单元粒子数、候选列表范围等单元数据 |
| 内层循环 | 8–10 | 同一 `ent` 中的候选对由普通 `for` 遍历；这里没有为每对再发起一个并行任务 |
| 写回对象 | 52–57 | 一次被接受的碰撞写回 `pid1`、`pid2` 两个粒子的速度；写两个粒子不代表两个线程 |
| 正文解释 | p.6，Listing 前一段 | 不同网格单元的碰撞可由不同 GPU thread 执行 |

**因此此处是“单元级并行 + 单元内部顺序碰撞”，不是“每线程一个粒子对”。** 普通 `for` 说明这份 Listing 的执行结构；它本身不代表所有 DSMC 软件都必须采用同一设计。

![Comet 2024 Listing 2 前半：单元索引 ent 与原文线程说明](assets/thread-evidence/comet2024_listing2_begin.png)

<details>
<summary>展开 Listing 2 后半：候选对循环、速度写回与 parallel_for 入口（PDF p.7）</summary>

![Comet 2024 Listing 2 后半：内层顺序循环与单元级并行入口](assets/thread-evidence/comet2024_listing2_continue.png)

</details>

便于检索的已有文本节选：[movement_excerpt.cpp](../notes/code/comet-2024-2025/movement_excerpt.cpp) · [elastic_collision_excerpt.cpp](../notes/code/comet-2024-2025/elastic_collision_excerpt.cpp)。这些文件做过排版整理和注释，不是完整求解器。本证据只对应 **2024 年这份弹性碰撞 Listing**，不能代替 2025 年全部非弹性／三维模型的线程证据。

<a id="gladkov2012"></a>
## 3. Gladkov 2012：算法 2 必须与 GPU 配置正文合读

来源：[原论文 PDF][G12] · [DOI](https://doi.org/10.1177/0037549711418787)。采用三维规则结构网格，直接编写 CUDA。

### 原文伪代码：Algorithm 2，PDF p.4／印刷 p.683

第 2 行定义单元内粒子数 `Nc`，第 4 行按候选碰撞次数循环，第 5–6 行在该单元内随机选两个粒子，第 8–15 行判断接受与否并处理速度。**算法 2 本身没有线程编号或 GPU 启动配置，只能说明一次单元碰撞任务的内部步骤。**

![Gladkov 2012 Algorithm 2：单元内候选对循环的原文伪代码](assets/thread-evidence/gladkov2012_algorithm2_collision.png)

### 决定线程映射的正文：§5.9，PDF p.10／印刷 p.689

作者在此明确让一个线程处理一个单元内的碰撞，并给出 `GridDim.x × GridDim.y` 个 blocks、每 block `GridDim.z` 个 threads 的配置。因此应组合成证据：**§5.9 的 thread → cell + Algorithm 2 的 cell → 候选对循环**。

![Gladkov 2012 §5.9：碰撞线程与单元对应关系](assets/thread-evidence/gladkov2012_collision_mapping.png)

### 移动的正文：§5.5，PDF p.7／印刷 p.686

本段明确移动与简单边界处理合并到同一 kernel，且一 thread 处理一粒子。它与碰撞采用不同的工作对象，不能混用初始化、cellID 或其他 kernel 的配置。

![Gladkov 2012 §5.5：移动一线程一粒子](assets/thread-evidence/gladkov2012_movement_statement.png)

<a id="goldsworthy2014"></a>
## 4. Goldsworthy 2014：block 管单元，碰撞 thread 管子单元

来源：[原论文 PDF][G14] · [DOI](https://doi.org/10.1016/j.compfluid.2014.01.033)。采用二维递归细分／合并的自适应笛卡尔网格，单元内另有碰撞子单元。

### 原文算法步骤与 Figure 2：PDF p.3／印刷 p.60

这是**正文编号步骤和算法图，不是 CUDA 源码 Listing**。步骤 1–2 说明每个单元分配线程团队并将粒子属性搬到 shared memory；步骤 3 将各碰撞子单元交给线程处理；Figure 2 明示 block 数对应 DSMC 单元数，主要配置为 64 threads／block。

![Goldsworthy 2014 §3 步骤与 Figure 2：单元、block、子单元与线程](assets/thread-evidence/goldsworthy2014_cell_algorithm.png)

### 原文移动步骤 8：PDF p.4／印刷 p.61

步骤 8 明确每个线程移动若干粒子，同时处理壁面交互和定位。结合上一页可得：**一个 block 管理一个 DSMC 单元；移动时每线程若干粒子，碰撞时每线程一个碰撞子单元。** 同一个线程团队在不同阶段的工作对象会变化。

![Goldsworthy 2014 步骤 8：每线程移动若干粒子](assets/thread-evidence/goldsworthy2014_movement_step8.png)

不能把论文的“碰撞子单元”简写成所有论文通用的“主网格单元”，也不能把论文主要算例的 64 threads／block 当作所有实现的统一配置。

<a id="sparta2019"></a>
## 5. SPARTA 2019：直接正文证据，不补造伪代码

来源：[原论文 PDF][S19] · [DOI](https://doi.org/10.1063/1.5108534)。采用分层自适应笛卡尔网格，GPU 路线为 Kokkos 的 CUDA 后端。

§2.8（PDF p.13）第一段直接区分：Move 与 Sort 是一线程对应一个粒子，Collide 是一线程对应一个网格单元。下一段进一步说明 Sort 通过原子操作构造单元粒子表，Collide 读取某单元对应的一行／列粒子索引。**这是明确的正文实现描述；本页不把自己写的 `parallel_for` 示例标成 SPARTA 论文源码。**

![SPARTA 2019 §2.8：Move、Sort、Collide 的线程分配原文](assets/thread-evidence/sparta2019_thread_mapping.png)

这一来源足以支持表中的粒度分类，但不足以确定当前版本的 policy、block 大小或所有碰撞模型分支的实现。

<a id="lo2014"></a>
## 6. Lo 2014：移动一线程多粒子的反例

来源：[原论文 PDF][L14] · [DOI](https://doi.org/10.1016/j.compfluid.2014.06.003)。采用均匀结构背景网格与边界 cut-cell，直接编写 CUDA。

§2.2（PDF p.2／印刷 p.115）把移动工作量写为每线程 `Np/Nthread + 1` 个粒子，随后明确单元内所有粒子的碰撞由一个线程处理。**据此可以否定“移动阶段一律一线程一个粒子”；也不能因使用 TAS 子单元选对，就推断一线程对应一个 TAS 子单元。**

![Lo 2014 §2.2：移动每线程多个粒子，碰撞每线程一个单元](assets/thread-evidence/lo2014_thread_mapping.png)

这里只保留原文工作分配描述，不把它推演成作者未展示的具体循环下标、取整规则或完整 CUDA kernel。

<a id="limits"></a>
## 7. 证据边界与汇报用法

| 读到的内容 | 可以说什么 | 不能据此说什么 |
| --- | --- | --- |
| `pos[tid]`、线程号计算及边界检查 | 这段移动 kernel 的有效 thread 对应一个粒子 | 该软件所有阶段都是粒子级并行 |
| 单元级 `parallel_for` + 内层普通 `for` | 这段代码的外层并行对象是单元，候选对在该任务内顺序处理 | 每一对对应一个 GPU thread；后端 block 配置已经明确 |
| 单元碰撞算法／伪代码，无线程声明 | 描述了单元内的碰撞步骤 | 已经证明 GPU 一线程一个单元；需要补线程配置来源 |
| 正文明示一线程一个单元／子单元 | 作者报告了相应线程映射 | 原文已提供可编译源码或当前版本已经实测验证 |

CHAOS 2015 的正文证据仍见[完整线程表](THREAD_GRID_MAPPING.md)；CHAOS 2018 的粒子定位不能代替其未展开的完整推进／碰撞映射；Li 2022 和 Comet-3D 2025 未充分披露的细节继续标为缺失，没有借其他年份代码填补。

所有图片均由本地原论文直接裁剪、栅格化，未改动图中文字。原始 PDF 的 SHA-256、裁剪坐标、页码、图像尺寸与证据类别见 [sources.json](assets/thread-evidence/sources.json)；复现方法见[图片来源说明](assets/thread-evidence/README.md)。引用及原材料权利归原作者／出版方。

[C17]: ../papers/Advanced%20parallelization%20strategies%20using%20hybrid%20MPI-CUDA%20octree%20DSMC%20method%20for%20modeling%20flow%20through%20porous%20media.pdf
[P1]: ../papers/zhang-2024.pdf
[G12]: ../papers/Graphics_processing_unit_based_direct_simulation_Monte_Carlo.pdf
[G14]: ../papers/A%20GPU%E2%80%93CUDA%20based%20direct%20simulation%20Monte%20Carlo%20algorithm%20for%20real%20gas.pdf
[S19]: ../papers/Direct%20Simulation%20Monte%20Carlo%20on%20petaflop%20supercomputers%20and%20beyond.pdf
[L14]: ../papers/Development%20of%20parallel%20direct%20simulation%20Monte%20Carlo%20method.pdf
