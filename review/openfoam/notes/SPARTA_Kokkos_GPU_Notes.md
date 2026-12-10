# 从 SPARTA/Kokkos 源码设计看 OpenFOAM GPU 版（`dsmcFoamGPU`）的构建思路

> 源码与算例参照：SPARTA Kokkos 模块（`src/KOKKOS/collide_vss_kokkos.cpp`、`particle_kokkos.cpp`、`bench/in.free` & `bench/in.collide`），对照 OpenFOAM `dsmcFoam+`（`noTimeCounter.C`）

SPARTA 的 Kokkos 实现是当前最成熟的开源 GPU DSMC 求解器之一。通过梳理其**显存数据管理、并行粒度划分、扁平化索引、并发冲突处理、粒子重排建表以及性能基准测试方法**，可以直接为将 OpenFOAM `dsmcFoam+` 移植到 GPU（构建 `dsmcFoamGPU`）提供可落地的架构模板。

---

## 1. 内存分层与数据驻留边界（Host vs. Device）

在 GPU 架构中，CPU 内存（Host）与 GPU 显存（Device）物理隔离，两者之间通过 **PCIe** 总线传输数据，带宽远低于显存内部带宽、延迟极高。因此，构建 OpenFOAM GPU 版本的第一原则是**数据尽量常驻显存，严禁在每个时间步内频繁在 CPU–GPU 之间搬运大数组**。

SPARTA/Kokkos 将数据按生命周期和访问方式严格划分为三类（读代码时可通过前缀快速识别）：

| 变量前缀 | 数据类型 / 定位 | 典型对象 | 传输策略与对 OpenFOAM GPU 的启示 |
| :--- | :--- | :--- | :--- |
| **`d_`** | **常驻显存大数组**（Device View） | `d_particles`（粒子数据）、`d_plist`（单元-粒子索引表）、`d_remain`（小数余数） | 初始化或重排后常驻 GPU 显存，整个时间步循环（移动 → 排序 → 碰撞 → 采样）全在 GPU 端闭环完成，不随时间步回传 CPU |
| **`k_`** | **双端托管数据**（`Kokkos::DualView`） | `k_cinfo`（单元体积等网格几何信息） | 同时维护 Host 与 Device 视图；对于静态网格，初始化上传后核函数内只通过 `.view_device()` 读取显存副本，无需每步同步 |
| **`h_`** / 标量 | **极少量控制与统计标量** | `d_scalars`（总碰撞数、尝试次数、溢出重试标志 `d_retry`） | 仅在核函数启动前后，通过 `Kokkos::deep_copy` 在 `h_` 与 `d_` 之间拷贝几个字节的标量，通信开销可忽略 |

---

## 2. 并行粒度划分与负载不均衡问题

DSMC 单个时间步内的不同物理阶段具有截然不同的数据依赖关系，因此**不能用同一种并行粒度一刀切**：

### 2.1 粒子移动阶段：按“粒子”并行
- **并行方式**：每个粒子仅根据自身位置、速度与时间步长推进运动，粒子之间互不依赖，最适合 **1 个 GPU 线程负责 1 个粒子**。
- **移植到 OpenFOAM 非结构网格的难点**：
  - SPARTA 采用笛卡尔网格，穿面判定只需简单的坐标加减与除法取整；
  - OpenFOAM 为任意非结构多面体网格（`polyMesh`），各单元面数不一，粒子追踪需要“单元 → 面列表 → 顶点”多层间接寻址，且不同粒子在一个时间步内穿过的网格数差异很大（有的 0 次，有的连续穿数个网格并撞壁面），容易引发 GPU **线程束分化（Warp Divergence）** 与负载不均衡，使移动阶段成为新的性能瓶颈。

### 2.2 粒子碰撞阶段：按“单元”并行
- **为什么不能按粒子对并行**：在同一网格单元内部，NTC 算法需要循环抽取多对粒子并原地更新其速度。若多个 GPU 线程同时处理同一个单元，不同碰撞对可能抽中**同一个粒子**，并发读写会导致粒子速度互相覆盖、物理结果失真。
- **并行方式**：不同网格单元之间的碰撞完全独立，因此采用 `Kokkos::RangePolicy` **按单元并行（1 个 GPU 线程负责 1 个网格单元 `icell`）**，单元内部的碰撞抽样循环保持串行执行。
- **随之而来的问题**：由于各网格内的粒子数 $N_p$ 分布不均匀（稀疏区几颗、加密区或激波区上百颗），会导致不同线程的计算量差异较大，出现**单元间的负载不均衡**。

---

## 3. 索引扁平化：用二维下标表替代指针与链表

在 CPU 版 OpenFOAM（如 `noTimeCounter.C`）中，单元与粒子的归属关系通过 `cellOccupancy`（`List<DynamicList<dsmcParcel*>>`）维护，重度依赖对象指针与动态链表。移植到 GPU 时必须彻底抛弃这种结构，原因有二：
1. CPU 端内存指针在 GPU 显存中无效；
2. GPU 核函数内部不支持 `DynamicList` 的动态内存申请与链表跳转，且链表访存极度不利于合并读取。

**SPARTA/Kokkos 的扁平化方案：**
- 将所有粒子紧凑地存放在一维连续大数组 **`d_particles`** 中；
- 另建一个二维整型索引表 **`d_plist(icell, i)`**，含义为：**“第 `icell` 个单元里的第 `i` 个粒子，在全局数组 `d_particles` 中的下标”**；
- 核函数内只需两次下标跳转即可精准定位粒子，全程**零指针、零动态链表**：

```cpp
Particle::OnePart* ipart = &d_particles[d_plist(icell, i)];
Particle::OnePart* jpart = &d_particles[d_plist(icell, j)];
```

### OpenFOAM (`noTimeCounter.C`) ↔ SPARTA/Kokkos 映射对照

| 物理动作 | OpenFOAM CPU (`noTimeCounter.C`) | SPARTA GPU (`collide_vss_kokkos.cpp`) |
| :--- | :--- | :--- |
| 遍历网格单元 | `forAll(cellOccupancy, cellI)`（串行） | `Kokkos::parallel_for(RangePolicy(0, nglocal), *this)`（并行） |
| 定位单元内粒子 | `cellParcels[candidateP]`（指针列表） | `d_particles[d_plist(icell, i)]`（扁平整型下标） |
| 跨步累加余数 | `collisionSelectionRemainder` | `d_remain(icell, 0, 0)` |
| 统计总碰撞数 | `collisions++` + MPI `reduce` | `Kokkos::atomic_inc` 或 `Kokkos::parallel_reduce` |

---

## 4. 并发冲突与显存溢出的工程处理套路

CPU 串行代码几乎无需考虑并发竞争与动态内存问题，而 GPU 核函数必须正面解决以下三类问题：

### 4.1 全局统计冲突（原子加 vs. 并行归约）
多个 GPU 线程同时对全局碰撞次数或尝试次数执行 `+1` 会发生写覆盖丢数。Kokkos 提供两种可选策略（源码中通过编译期宏 `ATOMIC_REDUCTION` 切换）：
1. **原子操作（`Kokkos::atomic_inc`）**：硬件层面保证多线程排队对同一地址加 1，逻辑简单，适合碰撞发生频率较低的场景；
2. **并行归约（`Kokkos::parallel_reduce`）**：每个线程在自己的局部私有变量中记账（如 `reduce.ncollide_one++`），核函数结束时由 Kokkos 自动进行树状归约汇总，全程无锁竞争，适合高频计数场景。

### 4.2 随机数并发冲突（线程独立状态池）
绝不能让上万个 GPU 线程共用同一个全局随机数生成器，否则会产生严重的数据竞争并破坏随机性分布。SPARTA 使用 Kokkos 提供的随机数状态池 `rand_pool`：
- 线程开始工作前通过 `rand_pool.get_state()` 借取一个**当前线程独占的随机数状态** `rand_gen`；
- **铁律（有借必有还）**：无论核函数是正常算完，还是中途提前退出（如单元粒子数 `np <= 1`、候选对 `nattempt == 0` 或触发溢出重试），都必须在 `return` 前调用 `rand_pool.free_state(rand_gen)` 归还状态。

### 4.3 禁止核函数内动态扩容（`d_retry` 回退重算机制）
GPU 核函数运行期间**不能像 CPU 的 `std::vector` 或 `DynamicList::append()` 那样动态 `realloc` 扩容**。SPARTA 的标准工程做法是**“预分配 + 溢出标记回退”**：
1. 核函数启动前，先按经验预分配一块固定大小的显存（如 `d_plist` 的列数上限、化学反应删除列表 `d_dellist` 长度）；
2. 核函数执行过程中若发现容量不足（例如粒子重排或反应生成新粒子超出上限），立即置 **`d_retry() = 1`** 并用原子取最大值记录所需新容量，归还 `rand_gen` 后直接退出核函数；
3. 外层 CPU 代码检测到 `h_retry() == 1` 后，在 Host 端对显存数组进行扩容并恢复状态，随后重新执行该步计算。

---

## 5. 粒子移动后的网格重建：`sort_kokkos()` 与“原子抢号法”

粒子完成移动（`move`）后，其所属网格 `icell` 会发生变化：此时**每个粒子知道自己属于哪个网格，但网格并不知道自己里面装了哪些粒子、一共有多少个**。

- **串行做法（CPU）**：遍历所有粒子，直接往对应网格的 `DynamicList` 里 `append`。
- **并行痛点（GPU）**：若多个粒子同时落入同一个网格 `icell`，多个 GPU 线程同时往 `d_plist(icell, ...)` 写入就会发生写冲突覆盖。

### 原子抢号法（Atomic Ticket-Taking）
在 `ParticleKokkos::sort_kokkos()` 中，并行粒度从碰撞阶段的“按单元”切换回**“按粒子并行”（1 个 GPU 线程负责 1 个粒子 `i`）**：

1. **查归属并原子抢号**：线程先读取粒子 `i` 所在的网格 `icell`，随后执行：
   ```cpp
   int idx = Kokkos::atomic_fetch_add(&d_cellcount(icell), 1);
   ```
   - **语义解析**：该原子操作不可分割地完成两件事——将 `d_cellcount(icell)` 加 1，并将**加之前的旧值**返回给当前线程作为独占坑位号 `idx`。
   - **效果**：即使多个线程同一时刻落入同一个网格，硬件也会强制串行发号，各线程因调度微小的先后差异，严丝合缝地领到 `0, 1, 2, ...` 互不重复的 `idx`，既完成了坑位分配，又同步统计出了 `d_cellcount(icell)`。
2. **按号入座与溢出检查**：
   - 若 `idx < d_plist.extent(1)`（未超预分配上限），直接写入 `d_plist(icell, idx) = i`；
   - 若 `idx >= d_plist.extent(1)`，沿用上文的 **`d_retry() = 1`** 机制，退出核函数交由 CPU 扩容后重新排序。
3. **顺序不影响物理正确性**：由于 GPU 线程调度顺序不确定，同一网格内粒子在 `d_plist(icell, ...)` 中的排列顺序每次可能不同；但 DSMC 碰撞本身采用随机抽样配对，因此这种排列顺序的变化完全不影响碰撞统计的物理正确性。

---

## 6. 性能基准测试方法论：`in.free` vs. `in.collide` 与“大步长打散”

### 6.1 控制变量法剥离模块耗时
SPARTA 官方测试集中的 `bench/in.free`（`collide none`）与 `bench/in.collide`（开启 VSS 碰撞）采用完全相同的几何区域、网格尺寸与粒子总数，唯一变量是是否开启碰撞。通过对比两者的运行耗时与模块占比（Move / Sort / Coll / Comm），可以精确剥离出**粒子排序（`sort_kokkos`）与碰撞核函数**的真实开销。

### 6.2 为什么 `in.collide` 要先跑 30 步大步长，再跑 100 步正常步长？
脚本中在正式计时（100 步正常步长 `7.00E-9`）之前，会先用大 10 倍的步长（`7.00E-8`）运行 30 步（注释：`# first equilibrate with large timestep to unsort particles`），原因在于 **GPU 显存的“整盒端”（Cache Line / 合并访存）硬件特性**：

1. **初始状态性能“虚高”**：刚通过 `create_particles` 生成粒子时，粒子是按网格顺序依次写入 `d_particles` 的（例如 0 号网格对应 `[0..9]`，1 号网格对应 `[10..19]`）。GPU 每次访问显存都会顺带抓回一整块连续内存（Cache Line，如 64B 或 128B），此时同一网格内的相邻粒子全部命中缓存，有效带宽利用率接近 100%，测出的耗时会远低于真实稳态工况。
2. **大步长“打散（unsort）”还原真实工况**：先用 10 倍大步长跑 30 步，让粒子快速跨网格运动，彻底打乱粒子在 `d_particles` 中的内存顺序与网格归属。此后同一网格内的粒子在全局数组中的下标高度离散，GPU 每次抓回一整块 Cache Line 往往只能用到其中 1 个目标粒子，真实暴露出随机访存下的显存带宽瓶颈。
3. **对 OpenFOAM GPU 版的工程启发**：在正式求解器中运行几百步后，粒子乱序同样会导致访存效率下降；因此在 `dsmcFoamGPU` 的长时模拟中，可参考大型 GPU 粒子程序的做法，**每隔一定步数执行一次粒子内存重排（Reorder），并考虑采用 SoA（Struct of Arrays）数据布局**，重新把同网格粒子的数据紧凑排列，恢复合并访存效率。

---

## 7. 总结：对构建 OpenFOAM GPU 版（`dsmcFoamGPU`）的借鉴清单

结合 OpenFOAM `dsmcFoam+` 的物理框架与 SPARTA/Kokkos 的 GPU 工程实践，构建 `dsmcFoamGPU` 的核心设计要点可归纳为：

1. **全流程显存常驻**：粒子属性、网格几何（`DualView` / 常驻显存）与单元索引表在时间步内不回传 CPU，仅同步少量标量统计与重试标志；
2. **去指针与扁平化**：将 `dsmcFoam+` 中的 `cellOccupancy`（指针动态列表）改造为连续粒子数组 + 二维扁平索引表 `d_plist(icell, idx)`；
3. **分阶段切换并行粒度**：移动与建表（`sort`）按**粒子**并行，碰撞与采样按**单元**并行；
4. **GPU 并发安全三件套**：原子抢号建表（`atomic_fetch_add`）+ 线程独立随机数池（`rand_pool`）+ 计数归约（`parallel_reduce` / `atomic_inc`）；
5. **稳健的容量管理**：用 `d_retry` 预分配重算机制替代所有核函数内的动态数组扩容；
6. **面向非结构网格的后续重点**：碰撞与排序迁移至 GPU 后，OpenFOAM 非结构多面体网格的粒子追踪（`move`）将成为最大瓶颈，后续需重点结合四面体剖分（如 `cudaParticlesFoam` 思路）与粒子内存重排（Reorder）进行针对性优化。
