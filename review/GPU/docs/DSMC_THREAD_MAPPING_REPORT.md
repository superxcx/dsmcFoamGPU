# GPU DSMC 文献调研：编程框架、网格类型与线程分配

更新：2026-11-25。核查范围为 **10 篇论文、11 条实现记录**，涵盖 2012–2025 年；其中 Li 2022 的 GPU／CPU 路线分别列出。原文证据部分收录 **6 篇论文的 13 处代码、伪代码、算法图及正文裁剪**。

本报告聚焦“每篇论文、每个算子、每个 thread 对应什么”，并与网格类型逐项对应。核查依据为论文相关方法章节、Listing、附录和已有代码节选，不包含求解器当前开发分支的运行验证。

阅读导航：[主要结论](#findings) · [逐篇对照](#mapping) · [网格分类](#grids) · [算子细分](#operators) · [原文截图与解读](#originals) · [证据边界](#gaps) · [参考文献](#references)

<a id="findings"></a>
## 1. 主要结论与比较口径

**碰撞阶段的工作对象通常是单元或叶节点。** Gladkov、Lo、CHAOS 已披露的 DSMC 实现以及 SPARTA，将单元／叶节点内的一组碰撞任务交给一个线程。Goldsworthy 2014 使用一个 block 管理一个 DSMC 单元，碰撞时每线程对应一个碰撞子单元。Comet 2024 的外层并行迭代对应单元 `ent`，候选粒子对在内部普通 `for` 循环中处理。[G12]、[L14]、[C15]、[C17]、[S19]、[G14]、[P1]

**移动阶段通常按粒子分配，但每线程粒子数并不统一。** CHAOS 2017 附录 A 以 `tid` 直接访问一个粒子；Gladkov 和 SPARTA 正文明示一线程一粒子。Lo 与 Goldsworthy 则存在一线程处理多个粒子的分配方式。Comet 的移动任务对应粒子槽位 `pid`，还需通过 `mask` 判断槽位是否有效。[C17]、[G12]、[S19]、[L14]、[G14]、[P1]

**网格类型、数据布局与线程映射应分开描述。** 本批文献同时包含规则笛卡尔网格、cut-cell、树形／层级自适应笛卡尔网格，以及三角形／四面体非结构网格。Morton 编码和叶节点线性存储属于数据组织方式，不能替代网格分类；相同网格也不必使用相同的 thread 分配。

CUDA 是 GPU 编程平台；Kokkos 是 C++ 并行库，GPU 版本可使用 CUDA 后端；OpenACC 是编译器指令接口。MPI+OpenMP 在 Li 2022 中是 CPU 路线，不能与 GPU kernel 线程等同。对库接口，本报告优先写明逻辑迭代对象，再结合正文说明其 GPU 线程含义。

<a id="mapping"></a>
## 2. 逐篇对照：框架、网格与移动／碰撞线程

表中“一线程一个对象”描述该算子的工作映射，不保证每个对象永久绑定同一个线程，也不表示所有启动线程同时驻留。对库接口另标“逻辑迭代”，具体硬件映射以实现和后端为准。**NR 表示本文未充分披露，不能按同类软件补齐。**

| 论文／代码版本 | 编程路线 | 网格类型：结构／非结构及具体形式 | 运动：每个 thread 对应什么 | 气相碰撞：每个 thread 对应什么 | 依据与位置（PDF 页序） |
| --- | --- | --- | --- | --- | --- |
| Gladkov 2012 [G12] | CUDA | **结构网格**：三维规则 DSMC 网格；另有规则几何检索网格 | **1 个粒子**；运动与简单边界在同一 kernel | **1 个 DSMC 单元**；线程内循环执行候选碰撞对 | 正文 §5.5 p.7；§5.9 pp.9–10、Fig.16；网格见 §5.1–5.2；[原图与解读](#gladkov2012) |
| Goldsworthy 2014 [G14] | CUDA + Thrust | **自适应笛卡尔树形网格**：二维矩形基格递归四分／合并；单元内另划碰撞子单元 | **本 block 所属单元内的若干粒子**；不是始终一线程一粒子 | **1 个碰撞子单元**；外层 **1 block／DSMC 单元**，文中主要配置 64 threads／block | 正文 §2–3 pp.2–4；Fig.2 p.3；网格 §3.1 p.4；[原图与解读](#goldsworthy2014) |
| Lo 2014 [L14] | CUDA | **结构背景网格 + cut-cell**：均匀笛卡尔背景，边界单元被固体切割；TAS 子单元用于选对 | **多个粒子**；原文按每线程 `Np/Nthread + 1` 描述工作量 | **1 个单元内的全部粒子碰撞**；TAS 不等于一个子单元一个 thread | 正文 §2.2 p.2；网格 §2.3 pp.2–3、Fig.2 p.4；[原图与解读](#lo2014) |
| CHAOS 2015 [C15] | MPI + CUDA + Thrust | **八叉树自适应笛卡尔划分**，树形网格单列；Morton 线性叶数组，不是三角形／四面体体网格 | 运动／气固检测按**粒子**分配；定位明确 **1 thread／粒子** | **1 个叶节点**；在线程内处理该叶粒子对 | 正文 §II.A–C pp.3–5；§II.E–F p.6 |
| CHAOS 2017 [C17] | MPI + CUDA + Thrust | **八叉树森林自适应笛卡尔划分**；实际叶节点为碰撞单元 | **1 个粒子**；附录 A 代码按 `tid` 访问粒子 | **1 个实际叶节点**；处理该叶节点内碰撞 | §2.3 p.5、Algorithm 1 p.6；§2.4 p.7；Appendix A p.16；[原图与解读](#chaos2017) |
| CHAOS PIC–DSMC 2018 [C18] | MPI + CUDA + cuBLAS | **两套独立八叉树森林**：C-FOT 按碰撞平均自由程，E-FOT 按德拜长度且加 2:1 约束 | 明确 **1 thread／带电粒子做定位**；位置／速度用 leapfrog 推进，但推进 kernel 的逐 thread 配置 NR | DSMC 基于 C-FOT、引用前作；**本文未重新展开碰撞 thread 映射**；本文羽流结果为无碰撞 PIC | §2.1–2.2 pp.3–5；§2.4.1 p.7；§2.4.2 p.9；结果范围见 p.3 |
| SPARTA 2019 [S19] | MPI + Kokkos；GPU 用 CUDA 后端 | **分层自适应笛卡尔网格**；各层规则子网格，细分数可配置，不限于八叉树 | **1 个粒子**；论文明确说明 | **1 个网格单元**；论文明确说明 | 网格 §2 pp.3–4；线程 §2.8 pp.13–14；[原图与解读](#sparta2019) |
| Li 2022：GPU 路线 [L22] | MPI + OpenACC | **非结构网格**；具体四面体／六面体／混合单元 NR | 正文提出 **1 thread／分子** 的粒子级并行；未给 gang／worker／vector 或 kernel 配置 | 同段涉及运动和碰撞，但**未展开碰撞按粒子、单元还是粒子对调度**；只说明私有变量／归约 | §3.2.3 pp.3–4；不能把概括性一句当成完整碰撞 kernel 代码 |
| Li 2022：CPU 路线 [L22] | MPI + OpenMP | 与 GPU 路线同为**非结构网格** | **CPU OpenMP 线程**分担并行循环；精确迭代对象／每线程任务数 NR | 精确映射 NR；已说明线程私有数组和归约 | §2.2.2 p.3；不是 GPU kernel 线程，不与 CUDA thread 等同 |
| Comet 2024 [P1] | MPI + Kokkos + Omega_h + PUMIPic | **非结构三角形网格**（二维）；粒子用 SCS 等独立结构组织 | **每个逻辑迭代对应 1 个粒子槽位 `pid`**，`mask` 为真才计算；正文说明不同粒子可由不同 GPU thread 处理 | **每个逻辑迭代对应 1 个三角单元 `ent`**；内部 `for` 顺序处理候选粒子对；不同单元可由不同 GPU thread 处理 | Listing 1 pp.3–4；Listing 2 pp.6–7；已有代码节选已核查；[原图与解读](#comet2024) |
| Comet-3D 2025 [P2] | 延续 MPI + Kokkos + Omega_h + PUMIPic | **非结构四面体网格**（三维），同时保留二维三角形算例 | 延续前作框架；**本文未重新给出逐 thread 的移动代码／配置** | 本文有非弹性碰撞 profiling，但**未重新给出逐 thread 映射**；2024 弹性 Listing 不能代表 2025 全部模型 | 网格 p.1、§II pp.2–4；性能 §IV.C pp.15–17；线程证据须回溯前作 |

同一篇 Li 2022 分成 CPU／GPU 两行，因此表中是 **10 篇论文、11 条实现记录**。同一系列不同年份也单独列出，避免把新旧版本的代码混为一谈。

<a id="grids"></a>
## 3. 网格分类与存储概念的区分

| 分类 | 本次论文 | 分类说明 |
| --- | --- | --- |
| 规则结构网格 | Gladkov；Lo 的背景网格 | 规则笛卡尔网格。Lo 必须补充 cut-cell，因为切割后流体部分的形状和体积并不规则。 |
| 笛卡尔树形／层级自适应网格 | Goldsworthy；CHAOS 2015／2017／2018；SPARTA | 从笛卡尔单元递归细分，整体有非均匀层级和不规则邻接，不能当成单一规则数组拓扑。表中单列，保留原文具体结构，不强行等同于一般体拟合非结构网格。 |
| 一般非结构网格 | Li；Comet | Li 未给单元形状；Comet 二维三角形、三维四面体明确。不能由 Li 的表面图推断内部体网格类型。 |

这是为避免歧义采用的比较分类，**不是声称树形网格在所有文献术语中都只能归于同一种大类**。若只写“结构／非结构”，会丢失对 GPU 访问方式很重要的层级、邻接和定位信息。

还需把 **DSMC 碰撞网格** 与 **固体表面三角面片** 分开：CHAOS 的壁面用了三角面片，不代表其气体体空间使用四面体网格。Morton 编码是树节点的编码与排序方法；叶节点线性存储和粒子按叶 ID 重排也不是同一个操作。[C15]、[C17]

<a id="operators"></a>
## 4. 各算子的线程对象与配置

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

<a id="originals"></a>
## 5. 原文截图、代码关键行与线程分配解读

以下保留原文材料类型、PDF 页码和关键行。代码摘录中的省略注释与中文解读由本报告添加；原图只作裁剪与栅格化。判定线程映射时，同时检查并行入口、数据访问对象和内层循环。

<a id="chaos2017"></a>
### 5.1 CHAOS 2017：移动看 tid，碰撞看叶节点

来源：[原论文 PDF][C17] · [DOI](https://doi.org/10.1016/j.compfluid.2017.02.020)。网格是八叉树森林自适应笛卡尔划分，实际叶节点承担碰撞单元的角色。

#### 原文代码：Appendix A，PDF p.16／印刷 p.85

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

#### 原文伪代码：Algorithm 1，PDF p.6／印刷 p.75

第 2–3 行明确按粒子数启动线程，并让 `tid` 处理数组位置 `tid` 的粒子。后续操作查询 octree／叶节点归属。**这个算法证明的是粒子定位／映射阶段；真正的位置推进要看上面的 Appendix A。**

![CHAOS 2017 Algorithm 1：粒子到叶节点的映射伪代码](assets/thread-evidence/chaos2017_algorithm1_mapping.png)

#### 碰撞的配套正文：§2.4，PDF p.7／印刷 p.76

本段前两句明确：线程数量按本 GPU 域内叶节点数量确定，每个 CUDA thread 处理分配给它的叶节点内的粒子碰撞。因而碰撞映射是 **thread → 叶节点内的一组碰撞任务**，不能将移动代码的 `tid → particle` 套到碰撞阶段。

![CHAOS 2017 §2.4：一线程对应一叶节点的碰撞说明](assets/thread-evidence/chaos2017_collision_statement.png)

截图同时保留该段的随机数描述；本节只用前两句判定碰撞映射。关于 `curand_init` 参数，应结合 Appendix B（PDF p.17）的实际调用核查。

<a id="comet2024"></a>
### 5.2 Comet 2024：粒子逻辑迭代与单元逻辑迭代

来源：[原论文 PDF][P1] · [DOI](https://doi.org/10.2514/6.2024-3951)。网格为二维非结构三角形；采用 Kokkos、Omega_h、PUMIPic 等 C++ 库。下面同时保留库级任务索引和正文对 GPU thread 的说明，避免把库调用当作完整 CUDA 启动配置。

#### 原文代码：Listing 1，PDF p.4

第 4–6 行的 lambda 接收 `e`、`pid`、`mask`；第 10–11 行用 `pid` 读取坐标和速度，第 13 行执行 `particle_movement(part_one)`；第 16 行通过 `ps::parallel_for(ptcls, ...)` 遍历粒子结构。**一次有效逻辑迭代处理一个粒子槽位，`mask` 为真才计算。** 相邻正文说明不同粒子可由不同 GPU thread 处理。

![Comet 2024 Listing 1：粒子级移动代码及正文](assets/thread-evidence/comet2024_listing1_movement.png)

注意 `e` 是提供给 lambda 的单元信息，不能仅因参数中出现它就把移动误判为单元级任务。该 Listing 没有展示完整结果写回路径，也没有给出 block 大小或槽位与硬件线程的永久绑定关系。

#### 原文代码：Listing 2，PDF pp.6–7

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
### 5.3 Gladkov 2012：算法 2 必须与 GPU 配置正文合读

来源：[原论文 PDF][G12] · [DOI](https://doi.org/10.1177/0037549711418787)。采用三维规则结构网格，直接编写 CUDA。

#### 原文伪代码：Algorithm 2，PDF p.4／印刷 p.683

第 2 行定义单元内粒子数 `Nc`，第 4 行按候选碰撞次数循环，第 5–6 行在该单元内随机选两个粒子，第 8–15 行判断接受与否并处理速度。**算法 2 本身没有线程编号或 GPU 启动配置，只能说明一次单元碰撞任务的内部步骤。**

![Gladkov 2012 Algorithm 2：单元内候选对循环的原文伪代码](assets/thread-evidence/gladkov2012_algorithm2_collision.png)

#### 决定线程映射的正文：§5.9，PDF p.10／印刷 p.689

作者在此明确让一个线程处理一个单元内的碰撞，并给出 `GridDim.x × GridDim.y` 个 blocks、每 block `GridDim.z` 个 threads 的配置。因此应组合成证据：**§5.9 的 thread → cell + Algorithm 2 的 cell → 候选对循环**。

![Gladkov 2012 §5.9：碰撞线程与单元对应关系](assets/thread-evidence/gladkov2012_collision_mapping.png)

#### 移动的正文：§5.5，PDF p.7／印刷 p.686

本段明确移动与简单边界处理合并到同一 kernel，且一 thread 处理一粒子。它与碰撞采用不同的工作对象，不能混用初始化、cellID 或其他 kernel 的配置。

![Gladkov 2012 §5.5：移动一线程一粒子](assets/thread-evidence/gladkov2012_movement_statement.png)

<a id="goldsworthy2014"></a>
### 5.4 Goldsworthy 2014：block 管单元，碰撞 thread 管子单元

来源：[原论文 PDF][G14] · [DOI](https://doi.org/10.1016/j.compfluid.2014.01.033)。采用二维递归细分／合并的自适应笛卡尔网格，单元内另有碰撞子单元。

#### 原文算法步骤与 Figure 2：PDF p.3／印刷 p.60

这是**正文编号步骤和算法图，不是 CUDA 源码 Listing**。步骤 1–2 说明每个单元分配线程团队并将粒子属性搬到 shared memory；步骤 3 将各碰撞子单元交给线程处理；Figure 2 明示 block 数对应 DSMC 单元数，主要配置为 64 threads／block。

![Goldsworthy 2014 §3 步骤与 Figure 2：单元、block、子单元与线程](assets/thread-evidence/goldsworthy2014_cell_algorithm.png)

#### 原文移动步骤 8：PDF p.4／印刷 p.61

步骤 8 明确每个线程移动若干粒子，同时处理壁面交互和定位。结合上一页可得：**一个 block 管理一个 DSMC 单元；移动时每线程若干粒子，碰撞时每线程一个碰撞子单元。** 同一个线程团队在不同阶段的工作对象会变化。

![Goldsworthy 2014 步骤 8：每线程移动若干粒子](assets/thread-evidence/goldsworthy2014_movement_step8.png)

不能把论文的“碰撞子单元”简写成所有论文通用的“主网格单元”，也不能把论文主要算例的 64 threads／block 当作所有实现的统一配置。

<a id="sparta2019"></a>
### 5.5 SPARTA 2019：Move、Sort 与 Collide 的正文说明

来源：[原论文 PDF][S19] · [DOI](https://doi.org/10.1063/1.5108534)。采用分层自适应笛卡尔网格，GPU 路线为 Kokkos 的 CUDA 后端。

§2.8（PDF p.13）第一段直接区分：Move 与 Sort 是一线程对应一个粒子，Collide 是一线程对应一个网格单元。下一段进一步说明 Sort 通过原子操作构造单元粒子表，Collide 读取某单元对应的一行／列粒子索引。**本段提供明确的线程映射描述，证据类型为论文正文。**

![SPARTA 2019 §2.8：Move、Sort、Collide 的线程分配原文](assets/thread-evidence/sparta2019_thread_mapping.png)

这一来源足以支持表中的粒度分类，但不足以确定当前版本的 policy、block 大小或所有碰撞模型分支的实现。

<a id="lo2014"></a>
### 5.6 Lo 2014：移动线程处理多个粒子

来源：[原论文 PDF][L14] · [DOI](https://doi.org/10.1016/j.compfluid.2014.06.003)。采用均匀结构背景网格与边界 cut-cell，直接编写 CUDA。

§2.2（PDF p.2／印刷 p.115）把移动工作量写为每线程 `Np/Nthread + 1` 个粒子，随后明确单元内所有粒子的碰撞由一个线程处理。**据此可以否定“移动阶段一律一线程一个粒子”；也不能因使用 TAS 子单元选对，就推断一线程对应一个 TAS 子单元。**

![Lo 2014 §2.2：移动每线程多个粒子，碰撞每线程一个单元](assets/thread-evidence/lo2014_thread_mapping.png)

这里只保留原文工作分配描述，不把它推演成作者未展示的具体循环下标、取整规则或完整 CUDA kernel。

<a id="gaps"></a>
## 6. 证据边界与尚未披露的细节

| 读到的内容 | 可以说什么 | 不能据此说什么 |
| --- | --- | --- |
| `pos[tid]`、线程号计算及边界检查 | 这段移动 kernel 的有效 thread 对应一个粒子 | 该软件所有阶段都是粒子级并行 |
| 单元级 `parallel_for` + 内层普通 `for` | 这段代码的外层并行对象是单元，候选对在该任务内顺序处理 | 每一对对应一个 GPU thread；后端 block 配置已经明确 |
| 单元碰撞算法／伪代码，无线程声明 | 描述了单元内的碰撞步骤 | 已经证明 GPU 一线程一个单元；需要补线程配置来源 |
| 正文明示一线程一个单元／子单元 | 作者报告了相应线程映射 | 原文已提供可编译源码或当前版本已经实测验证 |

CHAOS 2015 的正文证据仍见[完整线程表](#mapping)；CHAOS 2018 的粒子定位不能代替其未展开的完整推进／碰撞映射；Li 2022 和 Comet-3D 2025 未充分披露的细节继续标为缺失，没有借其他年份代码填补。

<a id="references"></a>
## 7. 参考文献与原文定位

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

截图来源与复现：13 张图片的 PDF 哈希、页码、裁剪坐标及证据类型见 [sources.json](assets/thread-evidence/sources.json)。原始图片和论文节选保留原作者／出版方权利。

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
