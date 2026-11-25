# DSMC GPU 软件框架、Kernel、存储与性能对比报告

更新：2026-11-25。范围：初版纳入的 9 篇论文／版本（2012–2025），不是所有 DSMC 软件的完整名录。新增导入的 CHAOS PIC–DSMC 2018 已纳入[10 篇全文的网格与线程专表](THREAD_GRID_MAPPING.md)，其性能未混入本报告。本文分析论文披露的实现；未编译这些求解器、未运行 GPU 基准，也不把后续软件功能回填为早期版本的能力。

[返回仓库首页](../README.md) · [性能数据 CSV](data/performance.csv) · [数据口径](data/README.md) · [仓库维护说明](REPOSITORY_GUIDE.md)

**主要结论：**这些实现的区别主要在数据组织、算子粒度、主机参与程度和多卡分解方式。现有资料能比较设计取舍及各自的扩展曲线，不能给出公平的跨框架速度或显存排名。原生 CUDA 并不自动更快，Kokkos 也不是一种独立编程语言。粒子规模、每单元占有量、几何和通信负载，通常比接口名称更能解释性能差异。

阅读导航：[证据口径](#evidence) · [框架](#frameworks) · [软件流程](#workflow) · [Kernel](#kernels) · [网格与粒子存储](#storage) · [动态存储与显存不足](#memory) · [随机数](#rng) · [负载与多卡通信](#communication) · [性能与规模](#performance) · [高效改写建议](#optimization) · [统一评测方案](#benchmark) · [来源](#sources)

<a id="evidence"></a>
## 1. 证据口径与比较规则

| 标记 | 含义 | 使用规则 |
| --- | --- | --- |
| 报告值 | 论文正文或表格直接给出的数字 | 保留硬件、算例、基线及页码 |
| 图示近似 | 从原图读取的近似值或范围 | 不当作原始日志；读图范围不等于置信区间 |
| 派生值 | 由已知数字按明确公式计算 | 不当作新增实验 |
| NR | 本次可核查资料没有充分披露 | 不表示没有实现，也不等于零 |
| 建议 | 本报告提出的工程方案 | 不归为作者已实现或已验证功能 |

主要依据是仓库的逐篇笔记、原图、CSV 和代码节选；Lo 2014 与 CHAOS 2017 的若干关键页在初版整理中重新对照本地 PDF。随后用户已导入 10 篇全文，网格和线程相关章节已逐篇核对，见[专表及页码](THREAD_GRID_MAPPING.md)和[全文目录](../papers/README.md)。性能数字仍按各条记录的原有证据口径使用，不能把全文已导入等同于已复现全部结果。来源编号 [G12] 等在末尾给出 DOI、笔记及定位。

比较时分别记录：**相对 CPU 的加速、GPU 强扩展、GPU 弱扩展、绝对吞吐、实际峰值显存**。设备标称容量不等于已用显存；内存带宽利用率也不等于显存容量占用率。不同碰撞模型、精度、网格和 CPU 基线的加速比不能排序后解释成框架优劣。

<a id="frameworks"></a>
## 2. 是直接写 CUDA，还是使用 Kokkos／OpenACC？

| 实现／论文版本 | 应用层 GPU 编程路线 | CPU／库职责 | GPU 与多卡覆盖 |
| --- | --- | --- | --- |
| Gladkov 2012 [G12] | 直接 CUDA；GPU radix sort | CPU 几何预处理、种子准备、最终统计处理 | 主要 DSMC 计算驻留单 GPU；多 GPU 为后续方向 |
| Goldsworthy 2014 [G14] | 直接 CUDA + Thrust | CPU 输入与输出；Thrust 索引、排序和属性重排 | 单 GPU 实现；多 GPU 只讨论扩展思路 |
| Lo 2014 [L14] | 直接 CUDA + CUDA SDK scan | CPU 输入、初态及最终宏观量处理 | 运动、索引、碰撞、采样在单 GPU |
| CHAOS 2015 [C15] | MPI + 直接 CUDA + Thrust + cuRAND | CPU 构树、重建、分区与 MPI；GPU 粒子阶段 | 实测到 8 GPU |
| CHAOS 2017 [C17] | MPI + 直接 CUDA + Thrust + cuRAND | CPU 八叉树森林和加权分区；GPU 运动、定位、碰撞、采样 | 强扩展到 16 GPU；弱扩展到 128 GPU |
| SPARTA 2019 [S19] | C++ + MPI + Kokkos；GPU 选 CUDA 后端 | Kokkos 表达并行和布局；CPU 仍负责部分自适应与均衡 | 单 V100 及最多 2048 V100 的性能图 |
| Li 2022 [L22] | MPI + OpenACC 指令；CUDA Unified Memory 管动态数据 | CPU 初始化、排序、采样；另有 MPI + OpenMP CPU 路线 | GPU 运动和碰撞；V100／A100 均测 1–8 卡 |
| Comet 2024 [P1] | C++ + MPI + Kokkos；Omega_h + PUMIPic | Omega_h 管非结构网格；PUMIPic 管粒子、迁移和重建 | 二维 group 弱扩展到 1920 GPU |
| Comet-3D 2025 [P2] | 延续 Kokkos／Omega_h／PUMIPic 路线 | 扩展到三维及更多碰撞物理；示例源码仍需区分年份 | 4–64 GPU 强扩展；三维 group 弱扩展到 1920 GPU |

Kokkos 是 **C++ 并行编程库**，提供执行策略、内存空间和数据布局抽象；OpenACC 是编译器指令接口；CUDA 是 NVIDIA GPU 编程平台及相关接口。三者不是相同层次的“语言”。Kokkos 的 CUDA 后端仍生成／执行 CUDA 设备代码，不能把它归成“完全不用 CUDA”。[Kokkos 官方介绍](https://kokkos.org/kokkos-core-wiki/ProgrammingGuide/Introduction.html)

**选型分析：**已有 C++ 求解器、需要多后端维护时，SPARTA／Comet 的路线更便于统一表达并行；深度控制 block、共享内存和特定设备路径时，可参考原生 CUDA 设计；已有 CPU 非结构代码希望渐进卸载时，Li 的 OpenACC 路线有参考价值。这里比较开发方式，未用统一实验验证三条路线的性能高低。

<a id="workflow"></a>
## 3. 软件流程：共同依赖与实现差异

下面是便于对照的运动优先流程，适合描述 SPARTA、CHAOS、Comet 的主要依赖。注入、采样和自适应时机依实现而异；Goldsworthy 的单元内顺序单列在表中。

```mermaid
flowchart TD
    A["初始化网格、几何、粒子与 RNG"] --> B["域分解；准备 GPU 数据和邻域网格"]
    B --> C["粒子移动、边界交互与定位"]
    C --> D{"本步追踪是否需要跨域继续？"}
    D -- 是 --> E["打包迁移粒子和剩余运动状态；交换并继续追踪"]
    E --> C
    D -- 否 --> F["完成归属迁移；建立单元粒子索引或 rebuild"]
    F --> G["局部碰撞选对及状态更新"]
    G --> H["采样、归约与按需输出"]
    H --> I{"触发自适应或重分区？"}
    I -- 是 --> J["更新网格和归属；重建邻域与设备数据"]
    J --> C
    I -- 否 --> C
```

图是逻辑依赖，不是统一的 kernel 启动清单；也不声称每种实现都采用图中的追踪循环。SPARTA 明确需要在 ghost 不足时重复 Move／Communicate。[S19 §2.2、§2.8]

| 实现 | 主要时间步组织 | 设计收益与代价 |
| --- | --- | --- |
| Gladkov | 运动／简单边界 → 复杂几何 → cellID → 排序索引 → 单元碰撞 → 统计 | 阶段粒度可分别优化；排序及间接速度访问有成本 |
| Goldsworthy | 单元数据载入 shared → 子单元索引 → 碰撞／采样／来流与状态／化学 → 运动 → 写回；全局索引重排与适应 | 一个 block 复用局部数据；单元计算内部分阶段同步，一些阶段线程空闲；不要把它强行改画成所有框架统一的 Move-first 次序 |
| Lo | 运动 → 注入 → scan 辅助索引 → 单元碰撞 → 按安排采样；另有 VTS 预运行 | 主要循环在 GPU；TAS／VTS 改变精度与工作量，不能只当作执行优化 |
| CHAOS | CPU 构树分区；GPU 运动／几何 → 叶定位 → 必要 MPI 迁移 → 按叶排序 → 碰撞／采样；周期性重建 | 适应不均匀流场；构树及主机中转会打断纯设备流程 |
| SPARTA | Create → Move ↔ Communicate → Sort → Collide → Stats | 碰撞前先落实粒子归属；ghost 换取更长本地追踪，仍有邻域内存成本 |
| Li | CPU 控制与排序／采样，GPU 运动／碰撞；迁移采用打包和进程内缓冲更新 | 渐进改造 CPU 代码；统一内存不能消除 CPU–GPU 数据迁移 |
| Comet | 移动 → 邻接搜索 → 按需迁移 → SCS rebuild → 选对 → 碰撞 | 库封装格粒子关联；search、migration、rebuild 都是整体时间的一部分 |

来源：[G12 §5]、[G14 §3–4 笔记]、[L14 §2]、[C15 §II]、[C17 §2]、[S19 §2]、[L22 §2–3]、[P1 pp.3–7]。候选碰撞对依赖当前位置及所属单元；迁移、索引更新与碰撞之间需要同步依赖，不能仅为了合并 kernel 而跨越它们。

<a id="kernels"></a>
## 4. Kernel 设计：颗粒度与算子拆分

按新导入全文逐篇核对的细表见[每篇论文／代码的网格类型与 thread 工作对象](THREAD_GRID_MAPPING.md)。其中明确区分 Comet 2024 的代码证据与 2025 年未重新披露的映射；Li 2022 的运动粒子级描述与碰撞具体映射缺口也分别记录。下表的 Comet 代码映射依据 2024 年版本。

可直接核查的原文伪代码、代码与线程配置截图见[线程分配证据页](THREAD_MAPPING_EVIDENCE.md)：包括 CHAOS 附录 A、Comet Listings 1–2、Gladkov Algorithm 2 及配套线程说明、Goldsworthy 算法步骤与 Fig.2，以及 SPARTA／Lo 正文。每处都区分外层并行对象和内层循环，避免仅凭碰撞公式推断线程粒度。

| 实现 | 移动／定位 | 碰撞粒度 | 索引与统计 | 主要约束 |
| --- | --- | --- | --- | --- |
| Gladkov | 运动一线程一粒子；cellID 可一线程多粒子 | 一线程一单元，单元内依次碰撞 | radix sort 粒子编号，建立 start/end；GPU 归约 | 候选对随机访问；重单元拖慢同 warp；排序编号不保证速度连续 |
| Goldsworthy | 一个 block 的线程分担该单元粒子 | 一 block／DSMC 单元；碰撞阶段一线程／碰撞子单元 | Thrust sort_by_key + gather；shared 复用；采样 atomicAdd | 示例 64 线程／block、约 6 kB shared、约 120 粒子容量；受共享内存、寄存器和同步制约 |
| Lo | 按粒子分配，每线程可追踪多个粒子 | 一线程处理一单元全部碰撞；TAS 选邻近伙伴 | scanLargeArray 辅助索引；shared 暂存采样 | 碰撞及部分索引成为瓶颈；cut-cell 与 VTS 引入不同路径 |
| CHAOS 2015／2017 | 运动、定位、气固检测按粒子 | 一线程／实际叶节点 | 按叶 ID 排粒子；采样按叶；气体体积估计按子单元 | 可按是否撞壁分组减少分歧；复杂几何和叶粒子数导致工作不均 |
| SPARTA 2019 | Move／Sort 一线程／粒子 | 一线程／单元 | 原子填充二维单元粒子索引；可周期性重排属性 | 原子热点、容量溢出、随机速度读写；GPU 基准每 10 步物理重排 |
| Li 2022 | 正文提出每分子可用一个线程模拟；准确 gang／worker／vector 映射 NR | GPU 碰撞，具体线程映射 NR | 壁面统计原子；私有量归约；CPU 排序／采样 | §3.2.3 的概括未展开碰撞调度，不能擅自填写“一线程一单元” |
| Comet | PUMIPic parallel_for 遍历粒子，mask 跳过无效槽位 | 选对和碰撞是独立逻辑算子；外层按单元，内层候选对顺序执行 | SCS rebuild；单元候选 ID 段与偏移 | 共享粒子写依赖；非弹性碰撞的内存访问瓶颈；具体 block 大小 NR |

来源：[G12 §§5.4–5.10]、[G14 Fig.2 及算法]、[L14 §2.2]、[C15 §II]、[C17 §2.3–2.4 与附录]、[S19 §2.8]、[L22 §3.2]、[P1 Listings 1–2、P2 Figs.16–19]。

**为何很多实现碰撞采用一线程一单元？**不同单元的粒子集合通常互不相交，而同单元的候选对可能共享粒子。例：先执行 A–B，再执行 A–C，第二次必须读取更新后的 A。把两个碰撞同时发给两个线程，即使对速度分量使用原子写入，也不能自动恢复原有碰撞语义。

**Goldsworthy 是不同设计点。**它用 block 共同加载单元数据，再以碰撞子单元分担工作；不是把同一单元所有候选对无条件同时执行。其优势取决于数据复用是否抵消共享内存占用、同步、线程闲置和全局重排成本。不能把约 120 粒子的历史参数当作现代设备最佳值。

<a id="storage"></a>
## 5. 存储设计：网格与粒子有什么区别？

网格保存几何、拓扑、体积、邻接、归属、单元统计和表面索引；粒子保存位置、速度、物种、内能等状态。两者通过 cellID、粒子索引段或带空槽的数据结构关联。**动态网格、动态粒子数、动态容量是三件不同的事。**

| 实现 | 网格／几何存储 | 粒子与格粒子关系 | 局部性及额外开销 |
| --- | --- | --- | --- |
| Gladkov | 规则 DSMC 网格；另有几何检索网格和面片索引 | 位置、速度各为 float4 数组；cellID、particleID；start/end 区间 | 仅排序 ID 不等于搬动属性；两条 float4 属性数组合计 32 B／粒子，只是部分数据 |
| Goldsworthy | 二维层级笛卡尔单元；父单元可保留为 inactive；局部碰撞子单元 | 属性数组按 cellID 排序后 gather，格内数据连续；block 搬到 shared | 物理重排提高局部性；inactive 单元、排序暂存、重排流量仍占资源 |
| Lo | 均匀笛卡尔背景网格 + cut-cell 流体面积／边界；TAS 子单元 | 粒子和单元在 global memory，scan 辅助关联；逐字段布局 NR | 不把 cut-cell 自动称为非结构体网格；共享采样存储不是全局显存容量 |
| CHAOS | Morton 顺序的线性叶节点；2017 森林与定位表；表面三角片关联 | 按叶 ID 重排属性，叶保存粒子起始位置和数量 | 线性叶数组避免指针树遍历；定位表、几何列表和排序暂存仍要计入 |
| SPARTA | 分层笛卡尔 owned／ghost 单元；独立表面数组与单元面片索引；可分布式表面 | Kokkos 数据布局；二维单元粒子表及计数；周期性属性重排 | 避免重复存顶点；ghost 和二维表容量冗余会增加存储；不能直接标为纯 SoA |
| Li | 非结构网格；具体单元类型、邻接布局 NR | 动态结构体借助 Unified Memory；粒子 AoS／SoA 布局 NR | 统一地址管理简化深拷贝；页迁移与 CPU 参与阶段仍有成本 |
| Comet 2D／3D | Omega_h 三角形／四面体非结构网格；PICpart 核心和 buffer | PUMIPic SCS（SELL-C-σ）；另列 CabanaM（AoSoA）和 DPS；本次性能测试用 SCS | SCS 有有效槽位 mask 和 rebuild；buffer、空槽、迁移与重建临时数组增加占用 |

来源同前述各篇算法章节，Comet 特别见 [P1 p.3]。SCS 不能直接改称 AoS 或 AoSoA；CabanaM 的 AoSoA 也不能套给 SCS。网格为 mesh-centric 的组织并不表示网格对象与粒子对象合并为一份数组。

概念上的 CSR 关联可写成 `offset[cell] : offset[cell+1]` 所指向的一段 `particle_id`；它是后续实现的一种候选方案，不是上述所有软件的真实布局。碰撞访问经常是 `velocity[particle_id[k]]`，索引连续与属性访问合并仍需分开验证。

<a id="memory"></a>
## 6. 动态存储、显存消耗与 OOM

### 6.1 已实现了什么，哪些还不清楚？

| 实现 | 动态变化的证据 | 容量管理证据 | 显存不足处理与边界 |
| --- | --- | --- | --- |
| Gladkov | 初始化压缩占位项，运行中更新粒子归属 | 通用运行时扩容 NR；自适应网格是未来方向 | 峰值显存与 OOM 恢复 NR |
| Goldsworthy | 网格分裂／合并；来流、化学反应改变粒子数 | 控制单元粒子数以适应 shared；全局数组增长策略 NR | 解决局部共享内存容量约束不等于解决全卡 OOM；实测峰值 NR |
| Lo | 注入、出域删除；VTS 处理权重变化 | 全局数组增长／内存池 NR | GTX590 在 3000 万粒子测试缺失，正文明确显存不足；未披露溢出到主机或恢复机制 |
| CHAOS | 周期性重构树、重新分区、粒子迁移及排序 | 临时数组和容量增长细节 NR | 域分解分摊数据；没有足够证据证明自动 OOM 恢复或超显存运行 |
| SPARTA | 粒子生成／删除、反应、网格适应及重分区 | 预留粒子空间；反应容量溢出可扩容并重新执行碰撞 | 是数组容量不足的处理；若设备总可用内存不足，扩容本身仍可能失败 |
| Li | Unified Memory 管动态数据结构 | 简化结构体深拷贝 | 未报告超显存容量实验、页迁移成本和失败恢复；不能写成“已解决显存不足” |
| Comet | 粒子增删、迁移、SCS rebuild；有网格适应展示 | 扩容倍率、内存池及增长峰值 NR | group／空间分解可分担数据；没有峰值显存或 OOM 恢复验证 |

来源：[G12 §5]、[G14 算法]、[L14 p.118]、[C15 §II]、[C17 §2]、[S19 §2.1、§2.8]、[L22 §3.1]、[P1 p.3、P2 性能章节]。

Lo 原文 p.118 列 GTX590 使用的设备全局内存为 1.5 GB、M2070 为 6 GB、K20 为 5 GB；这是设备容量。Table 1 的 Case 2 为 Kn=0.002、3000 万粒子，GTX590 缺项；同页 OOM 句将 Kn 写成 0.02，与表格不一致，本文按表格标识 Case 2 并保留此笔误。不能从“1.5 GB 跑不下”推出整个程序精确需要多少 B／粒子。[L14 §3.1、Table 1，PDF p.5]

### 6.2 能量化的内存信息

| 资料 | 可用数字 | 不能据此推出 |
| --- | --- | --- |
| Gladkov | 位置与速度两个 float4 合计 32 B／粒子；Hybrid Tausworthe 每个状态 16 B | 完整粒子成本为 32 B，或每粒子必然配一个 RNG 状态 |
| Goldsworthy | 约 6 kB shared／单元，约 120 粒子局部容量 | 6 kB 是全卡显存；全局数组也仅需相同比例 |
| SPARTA | 论文粗估约 100 B／粒子、200 B／网格单元、150 B／表面元素、4 B／单元–表面索引 | 所有 Kokkos GPU 编译配置都满足同一精确显存公式 |
| Lo | 明确的 OOM 个案及设备标称容量 | 峰值已用显存和可靠最大粒子数曲线 |
| Comet | 非弹性碰撞 profiling 的 Memory 约 40.04% | 占用了 40.04% 的显存容量；该图是吞吐指标 |
| Li、CHAOS | 有分解／迁移／动态存储设计 | 可与其他框架比较的峰值 GB 数据 |

因此，**目前只能比较内存机制，无法排名谁最省显存**。[G12 §5、G14 Fig.2、S19 §2.1、L14 Table 1、P2 Figs.17–19]

### 6.3 应怎样估算和测量（建议）

对每张 GPU 单独记账，示意模型为：

```text
M_peak = max_t [
  C_particle(t) * bytes_per_particle_record
  + M_mesh_owned(t) + M_mesh_buffer_or_ghost(t) + M_surface(t)
  + M_cell_particle_index(t) + M_rng(t)
  + M_send_recv(t) + M_sort_or_rebuild_scratch(t)
  + M_old_and_new_arrays_during_growth(t) + M_other(t)
]
```

`C_particle` 是分配容量而非有效粒子数；实际核算须避免把旧／新数组重复计入。SCS padding、单元粒子表容量、几何副本和双缓冲都应单列。每阶段峰值不能简单相加，必须看它们是否同时存活。

例如按 SPARTA 粗估，1000 万粒子和 100 万单元的基础项约为 `10^7×100 + 10^6×200 = 1.2×10^9 B`（约 1.2 GB／1.12 GiB）。这是**派生示例**，未包含 ghost、表面、RNG、临时数组和扩容峰值，不能当作 GPU 可容纳规模的承诺。

容量不足应分两级处理：有余量时扩大数组并重试；整卡空间不足时，需重新分配负载、缩减可重建缓存或使用经验证的分批／主机后备方案。重试碰撞必须恢复本次失败尝试的粒子、计数和 RNG 状态，避免重复碰撞。不得通过静默丢粒子使程序继续。以上为设计建议，非对各作者实现的补写。

<a id="rng"></a>
## 7. 随机数：生成器、状态和多卡流划分

| 实现 | 已知处理 | 仍需确认 |
| --- | --- | --- |
| Gladkov | 初始化 Mersenne Twister + DCMT；循环 Hybrid Tausworthe，4×32-bit 状态；CPU 侧种子准备 | 完整的跨线程相关性检验与重分区复现规则 |
| Goldsworthy | 新导入全文 §3、PDF p.4 明确所有随机数使用 cuRAND | 具体发生器类型、状态位置、流划分、种子与成本仍未充分披露 |
| Lo | 初态和碰撞需要随机抽样；本次核查未找到足够 RNG 实现说明 | 发生器、状态管理及并行流 NR |
| CHAOS 2015 | cuRAND；论文描述对叶节点初始化随机状态 | 具体跨 rank 全局流安排与重建后对应关系 NR |
| CHAOS 2017 | 附录 B：每叶节点 curandState；`curand_init(seed, tid, 0, &RandStates[tid])`；`curand_uniform_double` 取样 | 示例 seed 来自 time(NULL)，序列编号用本地 tid；未展示跨 MPI rank 唯一编号及树重建后的持久映射 |
| SPARTA 2019 | 使用随机抽样，论文未详述生成器 | 不能仅凭使用 Kokkos 就填入某种 Kokkos RNG 类型 |
| Li 2022 | GPU 设备端 MT19937-64，减少 CPU 预生成数组与传输 | 每线程状态、初始化、流独立性和状态显存成本 NR |
| Comet | 代码 get_state → drand → free_state | 池具体类型、seed、跨 rank 分流、调度无关复现 NR |

来源：[G12 §5 的 RNG 讨论]、[C15 §II]、[C17 §2.4、Appendix B，PDF p.17／印刷 p.86]、[S19 §2.8]、[L22 §3.2]、[P1 Listing 2]。

**CHAOS 2017 的表述修正：**正文使用“不同种子”的概括，但代码实际是共同 `seed` 加不同 `sequence=tid`。`curand_init` 是设备初始化函数，由作者的 kernel 调用；它不是一个直接启动的独立库 kernel。附录没有呈现完整分布式初始化，因而不能证明跨 rank 必然重复，也不能声称已经证明全局独立。cuRAND 官方文档区分 seed、sequence 和 offset。[cuRAND Device API](https://docs.nvidia.com/cuda/curand/device-api-overview.html#pseudorandom-sequences)

**实现建议：**将“无数据竞争”“随机流不重叠”“统计正确”“逐位复现”分别验收。状态池解决并发状态占用，不自动保证重排后获得同一随机序列。可评估持久全局粒子／单元 ID 对应的状态流，或基于事件编号的计数器方案；事件键需区分时间步、算子、碰撞尝试和抽样位置，网格细化／合并也要规定 ID 规则。若要跨分区逐位复现，还必须固定事件顺序和数值归约顺序，单独固定随机数并不充分。

<a id="communication"></a>
## 8. 负载均衡与多卡通信优化

| 实现 | 负载处理 | 跨卡通信路径／优化 | 证据边界 |
| --- | --- | --- | --- |
| Gladkov | 阶段不同线程映射；固定规则单元 | 单 GPU | 多 GPU 与 AMR 未实现于本文 |
| Goldsworthy | 单元粒子上／下限和自适应，缓解局部负载差 | 提议按单元编号分区，索引阶段迁移，讨论设备直接传输 | 属于展望，没有 MPI 多 GPU 结果 |
| Lo | TAS／VTS 改善离散与粒子统计；不是多卡均衡 | 单 GPU | 不把局部时间步算法写成动态 MPI 均衡 |
| CHAOS 2015 | Morton 连续叶区段，周期重建；等叶权重不能反映复杂几何成本 | GPU → CPU → 非阻塞 MPI → CPU → GPU | 主机中转、几何负载和通信限制 8 卡效率 |
| CHAOS 2017 | 叶权重考虑粒子、碰撞频率、三角片；先短跑估计成本 | cudaMemcpyAsync + 非阻塞 MPI，CPU 中转；森林在叶层级分区 | 异步 API 不等于全部通信均被覆盖；16 卡改进权重的收益有直接对照 |
| SPARTA | RCB 紧凑分区；单元数、粒子数或近期计算耗时权重 | ghost 支持本地追踪；已知邻居的不规则批量迁移；分布式表面减少复制 | 论文未明确 CUDA-aware MPI／GPUDirect；重分区、统计还有额外通信 |
| Li | 进程内多子分区迁移先缓冲，运动后更新 | 跨进程分子信息打包，减少消息开销 | 动态负载均衡为未来工作；不能写成已完成 |
| Comet | domain 空间分区 + group 粒子分担；PICpart buffer | 本地邻接搜索、按归属迁移及 rebuild | group 分担不等于已实现计时驱动动态均衡；GPU-aware／RDMA 路径 NR |

来源：[C15 §II、§III]、[C17 §2.2–2.3、§3.3]、[S19 §2.2–2.5]、[L22 §2.1、结论]、[P1 pp.2–5、P2 pp.14–15]。

CHAOS 2017 外流 Case 4 的三因素权重为 75%／20%／5%，碳毡为 50%／30%／20%；原文未充分给出量纲归一化实现，不能直接把百分比乘原始计数就声称复现。外流 16 GPU 效率约从 55% 提升至 65%，即 **10 个百分点**，支持更合理工作量估计有效，但通信代价仍在。[C17 Figs.14–16]

多卡整步成本更接近 `max_rank(计算 + 未覆盖通信 + 维护)`，而不是平均计算时间。报告均衡效果应同时看各 rank 的耗时、粒子、碰撞次数、几何测试次数、发送量和显存峰值。按粒子数均分可能把高碰撞率或复杂壁面区域集中到少数卡；按显存均分也可能造成计算不均。这是后续评测与算法设计应共同处理的问题。

<a id="performance"></a>
## 9. 网格、粒子、卡数与性能

### 9.1 单卡结果：每行只在自己的基准下成立

| 实现／算例 | 网格与粒子规模 | GPU／CPU 基线 | 性能 | 数字性质与定位 |
| --- | --- | --- | --- | --- |
| Gladkov，最高加速配置 | 正文 73,728 单元，368,640 粒子；Table 1 维度乘积却为 69,120 | 1×C2050／Core i7 Bird DSMC3 串行、单精度 | 最高约 65× | 正文报告；相关加速图表在已有源文件中缺失 [G12 §6] |
| Gladkov，复杂几何 | 32,768 单元；131,072–1,048,576 粒子；200,000 步 | 1×C2050 | 154.107–966.121 s；最大规模约 4.831 ms／步、217.1 M 粒子步／s | 时间为报告值，后两项派生；不是上述 65× 的配对实验 [G12 Table 2] |
| Goldsworthy | 自适应，局部约 10–120 粒子范围；完整基准规模未纳入现有笔记 | 单 GPU；设备与统一计时证据待补 | NR | 当前材料适合比较设计；不补造加速比 [G14] |
| Lo，方腔 Case 1 | 1000 万粒子；网格数在本次核查的速度测试段未充分披露；5000 步 | 单 M2070／GTX590／K20；CPU X5670 单核 | 1088.7／736.6／477.7 s；13.02／19.24／29.67× | Table 1 报告值；该性能算例未用 cut-cell [L14 p.118] |
| Lo，方腔 Case 2 | 3000 万粒子；5000 步 | 单 M2070／K20；同 CPU 基线 | 3520.4／1720.7 s；15.44／31.59×；GTX590 OOM | Table 1 与正文；OOM 不是 0 秒或 0× [L14] |
| CHAOS 2015 四算例 | 热浴约 420–450 万粒子；流动约 520–580 万；单球流动正文约 25 万叶 | 1×K20／Xeon X5550 串行 | 单卡／CPU 约 11.5–30× | 各算例条件不同，表与正文粒子数不一致 [C15 §III] |
| SPARTA，均匀氩气 | 32,768,000 粒子；每格 10 粒子，推算 3,276,800 格 | 1×V100／32 核 Haswell 节点 | 约 605 M 粒子步／s；同规模 Haswell 约 140 M，即约 4.3× | Fig.5 近似数字化；CPU 基线为整个节点 [S19] |
| Li，类 X38 | 约 700 万非结构单元、1.4 亿粒子 | 1×V100／1×A100；文中 Gold 6244 单核基线 | 4.42×／8.45× | Fig.9 标注；平台主机不同，绝对时间 NR [L22] |
| Comet 2D／3D | 见下方多卡表 | 没有本次强扩展算例的单 GPU 实测基准 | 公平单卡速度及 CPU 加速比 NR | 4 GPU 起点不能写成单卡 [P1、P2] |

SPARTA 32K 粒子时 V100 约 35 M 粒子步／s，Haswell 节点约 450 M；大规模时才转为 GPU 优势。因此“用 GPU”不保证小问题更快。该曲线来自均匀气体，不能直接套到高超声速复杂壁面／反应问题。[S19 Fig.5]

### 9.2 多卡强扩展与弱扩展

设相同任务的耗时为 `T(p)`，基准卡数为 `p0`：

```text
强扩展加速 S(p;p0) = T(p0) / T(p)
强扩展效率 E = S(p;p0) / (p/p0)
弱扩展时间保持率 Eweak = T(p0) / T(p)
```

弱扩展公式需先说明工作量如何随设备增长。对于同总工作量的每卡吞吐 `q(p)`，强扩展效率为 `q(p)/q(p0)`，总吞吐为 `p*q(p)`。

| 实现／测试 | 规模和卡数 | 结果与基准 | 判断 |
| --- | --- | --- | --- |
| CHAOS 2015，热浴单球／聚集体 | 1→8 K20；约数百万粒子，参数差异见上表 | 8／1 卡约 4.8×／6×；派生效率 60%／75% | 分别比较两种几何；相对 CPU 约 63×／69× 另属一种口径 |
| CHAOS 2015，Mach 1.92 单球／聚集体 | 1→8 K20 | 8／1 卡约 3×／4.5×；效率 37.5%／56.25% | 摘要的高效率概括不能覆盖全部算例 |
| CHAOS 2017，外流 Case 4 | Table 1 平均 2,123,886 叶、约 1 亿粒子；2→16 K20 | 8 卡近 100%；16 卡初始约 55%、改权重约 65%（均以 2 卡基线） | 16 卡改进后相对 2 卡约 5.2×，为派生值 |
| CHAOS 2017，碳毡 Case B 强扩展 | 2→16 K20；§3.3 约 2100 万粒子 | 16 卡约 86% 效率；相对 2 卡约 6.88× | Table 2 写 6000 万粒子／4,870,160 平均叶；不能无说明拼接到该强扩展运行 |
| CHAOS 2017，碳毡弱扩展 | 8→128 K20；2160 万→3.363 亿粒子；几何／总叶数保持不变 | 末点效率读图约 120%，以 8 卡为基准 | 每卡粒子近似固定，但每卡几何／叶工作下降；不能解释为通信零开销 |
| SPARTA 强扩展 | 最右端 2048 V100＝512 节点；GPU 曲线总粒子数标签为 1M、8M、128M、1B、8B，最右端属于 8B 曲线 | 论文按每 GPU 吞吐绘图；保留原图规模标签，不擅自将缩写换成精确整数；未转录全曲线及统一效率 | BG/Q 的约 1 万亿粒子是 CPU 平台，不能标成 V100 规模 |
| Li，X38／V100 | 约 700 万格、1.4 亿粒子；1→8 GPU | CPU 加速比 4.42→18.90；派生 8／1 卡 4.28×、效率 53.5% | 需相同 CPU 参考基准成立 |
| Li，X38／A100 | 同类算例；1→8 GPU | CPU 加速比 8.45→32.04；派生 8／1 卡 3.79×、效率 47.4% | A100 绝对加速高，但自身强扩展效率低于该 V100 测试 |
| Comet 2024 二维弱扩展 | Polaris；250,167 三角格；16→1920 GPU，group 1→120；2000 步 | 末点归一化时间约 1.17；效率约 85% | 固定空间网格；原文约 50 粒子／格设置，未逐点给出最终总粒子数 |
| Comet 2025 三维弱扩展 | Polaris；5,366,674 四面体格；64→1920 GPU，group 1→30；3000 步 | 末点时间约 1.11；效率约 90% | 自由流附近约 150 粒子／格不能乘全域网格来冒充真实总粒子数 |
| Comet 2025 二维强扩展 | 二维网格指向前作 250,167 三角格；5 亿粒子；4→64 GPU | 相对 4 卡约 10.8–11.0×，效率约 68% | 原图末点约 43–44，须除以起点约 4；读图推算 |
| Comet 2025 三维强扩展 | 5,366,674 四面体格；3 亿粒子；4→64 GPU | 相对 4 卡约 8.3–8.5×，效率约 52% | 末点约 33–34；没有单卡实测；读图范围不是置信区间 |

来源：[C15 §III]、[C17 Tables 1–3、Figs.14–18]、[S19 Fig.6]、[L22 Fig.9]、[P1 Fig.10、P2 Figs.14–15]。Comet 原文平台名为 Polaris；表内沿用平台名，未据平台常见配置反推每次运行的 GPU 显存规格。

### 9.3 哪些性能解释成立？

1. **每卡工作量决定利用率。**SPARTA 单卡规模曲线及 Comet 强扩展均支持关注每卡粒子数量；但还需看单元数量、占有量分布和几何成本。
2. **负载模型能影响扩展。**CHAOS 2017 改权重前后有直接对照；其收益不能全部归给 CUDA 或 Morton 编码。
3. **局部 kernel 快不等于整步快。**Lo 的移动模块最高约 50.20×，对应整体约 31.59×；Comet 的搜索、迁移、rebuild 也消耗时间。
4. **不同弱扩展不能简单排名。**Comet 2D 起点 16 卡、增长 120 倍，3D 起点 64 卡、增长 30 倍；CHAOS 固定全局几何。效率数字的工作定义不同。
5. **没有显存冠军的证据。**现有数据未给出统一的每卡实际峰值、占有量与暂存账目；不得以吞吐图替代容量数据。

### 9.4 保留的原始材料问题

| 材料 | 不一致或缺口 | 本报告处理 |
| --- | --- | --- |
| Gladkov | 最高加速网格数与维度乘积不符；所读文件缺相关图表 | 同时注明，不擅自修正网格维度 |
| Lo | OOM 句 Kn=0.02，表格 Case 2 为 0.002 | 以表格定位 3000 万粒子算例，保留笔误说明 |
| CHAOS 2015 | 表与正文热浴／流动粒子数不同 | 保留各自范围及具体语境 |
| CHAOS 2017 | Table 2、强扩展段、弱扩展 Table 3 的 Case B 粒子数不同 | 不把 6000 万、2100 万、2160 万合为同一运行 |
| Li | Fig.10 重复 Fig.9，却称单卡基准；CPU 峰值核数图文不一 | GPU 效率由 Fig.9 重算；不引用重复图为独立证据 |
| Comet | 3D 单元／总图注有文字歧义；强扩展首点约 4 | 按正文与子图识别算例；以实际 4 卡起点归一化 |

<a id="optimization"></a>
## 10. Kernel 如何高效改写：面向后续实现的建议

以下为建议，不代表仓库已经有这些优化代码或跑出了加速结果。先按 profiling 找主耗时，再选方案；所有变更应同时检查整步耗时与 DSMC 统计。

| 算子／问题 | 可试的改写 | CUDA／Kokkos 表达方向 | 必须检查的代价与正确性 |
| --- | --- | --- | --- |
| 运动中多数粒子很简单，少数复杂撞壁 | 简单路径推进 + 标记困难粒子 + compact 工作队列，再做复杂追踪 | CUDA kernel + scan；Kokkos parallel_for／parallel_scan | 分队列与启动成本是否小于分支损失；保存剩余飞行时间，不能漏多次反射 |
| 每步对全部粒子做昂贵全局排序 | 比较 count → scan → scatter 的单元索引与 radix sort；按实测确定物理重排频率 | 原子直方图、前缀和、scatter；布局使用可配置 View | 热单元原子争用、临时空间；索引更新不能延后，属性重排才可独立调频 |
| 碰撞一线程一格遇到重尾占有量 | 先将轻／重单元分组；轻单元保留简单映射，重单元评估 team/block 协作加载和归约 | CUDA block/shared；Kokkos TeamPolicy／team scratch | 协作加载不代表候选对可并行写；需保留依赖；不能只因性能需要任意改变碰撞单元 |
| 速度和内能随机读写 | 比较属性 SoA／AoSoA、按格物理重排、减少重复读取、局部缓存 | CUDA 显式布局；Kokkos View layout／分层执行 | 向量化、合并访存、寄存器和 shared 占用；端到端重排成本 |
| 选对与碰撞分离导致候选 ID 数组很大 | 在物理语义允许时评估局部生成并立即消费候选对，减少中间数组 | 单元局部循环或 team 内串行消费 | 原有“先选全体再执行”的随机消耗顺序、数据依赖可能变化；需统计验证 |
| 壁面／网格统计原子热点 | warp／block 或 team 局部汇总，再写全局；稀疏热点单独处理 | CUDA reduction；Kokkos parallel_reduce 或局部 scratch | 私有副本数和显存成本；浮点求和顺序可能改变 |
| RNG 状态加载与初始化占比高 | 状态复用、减少往返；评估按实体的状态流或事件计数器生成 | CUDA cuRAND 或经验证库；Kokkos 随机池／适配实现 | 不用每步重复同 seed 初始化；跨 rank／迁移／重试不复用不应重复的随机流 |
| 大量小 kernel | 融合同一并行粒度且数据依赖局部的简单操作，如移动＋简单边界 | CUDA 合并 kernel；Kokkos 合并 functor 工作 | 融合增加寄存器、分歧和 live data；不得跨全局排序、通信或必要同步屏障 |
| 多卡迁移明显阻塞 | 设备端紧凑打包，按目标 rank 聚合；内部粒子计算与边界交换分离 | 在运行时／MPI 支持时评估设备缓冲通信、异步传输与事件 | MPI 进展、buffer 生命周期、接收完成依赖；必须实测覆盖比例，不能由非阻塞 API 推断 |
| 单元占有量或几何工作失衡 | 用实测 move/collide/geometry 成本加权，兼顾容量和迁移量，设置重分区阈值 | MPI 层成本模型，设备端收集统计 | 重分区成本能否在后续步数摊销；索引、RNG 归属、表面统计是否正确迁移 |

这些建议分别由前述实现暴露的结构问题提出，不是框架排名。优先顺序可采用：**完整阶段计时 → 保持设备驻留 → 修复索引／数据局部性 → 减少负载长尾 → 优化通信 → 评估更复杂的碰撞并行**。NVIDIA 对减少主机设备传输与合并访问的原则见 [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)。

验收至少包括：封闭弹性碰撞的质量／动量／能量守恒，碰撞接受率和频率，平衡分布及松弛行为，复杂边界热流／剪切应力，多 rank 迁移前后粒子守恒，增长／失败重试无重复事件。统计方法和允许误差由对应物理模型确定；只看温度吻合不足以验证所有碰撞调度。

<a id="benchmark"></a>
## 11. 后续统一评测应该怎样做？

本仓库当前没有完整求解器与输入集，以下是可执行的评测规范，不是已完成的实验。正式结果应另建原始日志和元数据目录，不混入文献报告值。

| 评测维度 | 最小要求 |
| --- | --- |
| 代码与平台 | 求解器 commit／release、编译器与 flags、后端、CUDA／MPI 版本、精度；GPU 型号／容量、每节点卡数、互连、CPU 核数及绑定 |
| 对齐算例 | 相同几何、边界、物种、碰撞／反应模型、粒子权重、时间步和物理时间；网格不同则按达到相同物理误差比较 |
| 单卡扫描 | 粒子总量、单元数、每格粒子分布分别记录；包含均匀热浴、非均匀流与复杂几何 |
| 强扩展 | 固定网格、粒子和工作量，1／2／4／8…卡；若单卡容纳不下，以最小可运行 p0 卡为真实基线 |
| 弱扩展 | 至少区分空间网格随卡数增长、固定空间的 group 粒子扩展；明确几何、叶数、粒子分别如何变化 |
| 阶段计时 | 初始化、自适应、move、search、sort／rebuild、collide、stats、D2H／H2D、MPI、等待、输出；重叠区间避免重复相加 |
| 总量指标 | 墙钟时间、ms／步、粒子步／秒；变量粒子数用累计 `sum_step Np(step)`，不只用最终粒子数 |
| 显存 | 每 rank 峰值和分项容量；有效粒子与分配槽位；通信与重建并存峰值；最大 rank 而非仅平均 |
| 负载与通信 | 最慢／平均 rank 耗时、粒子与碰撞量分布、发送字节／消息数、邻居数、未覆盖通信和重分区成本 |
| 统计可信度 | 预热、重复运行、随机种子策略，报告中位数及波动；区分异步 kernel 提交时间与完成时间 |
| 容量与故障 | 注入／反应增长、接收突增、容量重试、整卡空间不足；记录是否恢复、是否保留正确粒子与随机状态 |
| 物理一致性 | 守恒、碰撞统计、热浴分布、边界量等；不同精度或算法需说明误差变化 |

完成这些条件后，才有依据回答“同一硬件下哪个更快／更省显存”。当前最有价值的可复用设计是：SPARTA 的紧凑分区与 ghost、CHAOS 的几何相关负载权重、Comet 的非结构网格粒子库分工，以及 Goldsworthy 的单元局部数据复用。采用哪一个应由目标网格、物理模型、规模和实测瓶颈决定。

<a id="sources"></a>
## 12. 来源与可追溯入口

| 编号 | 原文与仓库入口 | 本报告主要使用的位置 |
| --- | --- | --- |
| G12 | Gladkov et al., 2012, *Graphics processing unit based direct simulation Monte Carlo*. [DOI](https://doi.org/10.1177/0037549711418787) · [笔记](../notes/Gladkov_2012_GPU_DSMC_Parallel_Reading_Notes.md) · [Table 2 数据](../notes/data/gladkov_2012_table2.csv) | §5 并行／存储／RNG；§6–7、Table 2 性能；新导入全文见[目录](../papers/README.md) |
| G14 | Goldsworthy, 2014, *A GPU–CUDA based direct simulation Monte Carlo algorithm for real gas flows*. [DOI](https://doi.org/10.1016/j.compfluid.2014.01.033) · [笔记](../notes/DSMC_GPU_CUDA_Reading_Notes.md) | Fig.2、单元流程、shared、Thrust 与多 GPU 展望；完整性能数据待补 |
| L14 | Lo et al., 2014, *Development of parallel direct simulation Monte Carlo method using a cut-cell Cartesian grid on a single graphics processor*. [DOI](https://doi.org/10.1016/j.compfluid.2014.06.003) · [笔记](../notes/Lo_2014_CutCell_GPU_DSMC_Reading_Notes.md) · [本地 PDF](../papers/Development%20of%20parallel%20direct%20simulation%20Monte%20Carlo%20method.pdf) | §2、Table 1／4，印刷 pp.115–118、123；本次复核 p.118 计时、容量和 OOM |
| C15 | Jambunathan & Levin, 2015, *A Hybrid CPU-GPU Parallel Octree Direct Simulation Monte Carlo Approach*. [DOI](https://doi.org/10.2514/6.2015-3057) · [笔记](../notes/CHAOS_Octree_DSMC_Reading_Notes.md) · [本地 PDF](../papers/A%20Hybrid%20CPU-GPU%20Parallel%20Octree%20Direct%20Simulation.pdf) | §II 方法，§III 四算例；[性能数据](../notes/data/chaos_2015_performance.csv) |
| C17 | Jambunathan & Levin, 2017, MPI–CUDA 八叉树多孔介质工作. [DOI](https://doi.org/10.1016/j.compfluid.2017.02.020) · [笔记](../notes/CHAOS_2017_MPI_CUDA_Porous_Media_Reading_Notes.md) · [本地 PDF](../papers/Advanced%20parallelization%20strategies%20using%20hybrid%20MPI-CUDA%20octree%20DSMC%20method%20for%20modeling%20flow%20through%20porous%20media.pdf) | §2、Tables 1–3、Figs.14–18、Appendix B；本次复核表格叶数及 RNG 代码 |
| S19 | Plimpton et al., 2019, *Direct simulation Monte Carlo on petaflop supercomputers and beyond*. [DOI](https://doi.org/10.1063/1.5108534) · [笔记](../notes/SPARTA_2019_Petaflop_DSMC_Reading_Notes.md) · [Fig.5 数字化数据](../notes/data/sparta_2019_fig5_digitized.csv) | §2.1–2.8、§3、Figs.5–6；作者稿 PDF 页序沿用笔记 |
| L22 | Li et al., 2022, *Massively parallel acceleration of unstructured DSMC computing*. [DOI](https://doi.org/10.1145/3560442.3560443) · [笔记](../notes/Li_2022_Unstructured_DSMC_Reading_Notes.md) | §§2–4、Fig.9；源码、峰值显存和完整日志未提供 |
| P1 | Zhang, 2024, *Comet: Development of an Unstructured Mesh Direct Simulation Monte Carlo Code on GPUs*. [DOI](https://doi.org/10.2514/6.2024-3951) · [合并报告](../notes/Comet_2024_2025_GPU_DSMC_Reading_Notes.md) | pp.2–7 架构／Listing，pp.10–11 弱扩展；[代码出处](../notes/code/comet-2024-2025/README.md) |
| P2 | Zhang, 2025, *Comet-3D: GPU-accelerated Three-Dimensional Direct Simulation Monte Carlo Code Using Unstructured Mesh*. [DOI](https://doi.org/10.2514/6.2025-1532) · [来源和文件哈希](../notes/assets/comet-2024-2025/SOURCES.md) | pp.14–17、Figs.14–19；[强扩展数据](../notes/data/comet-2024-2025/strong_scaling.csv) |

官方文档仅用于解释编程接口和通用工程建议，不作为论文已实现某项功能的证据。原图、论文和代码节选的权利归原作者／出版方；本次整理不变更原始材料的许可。
