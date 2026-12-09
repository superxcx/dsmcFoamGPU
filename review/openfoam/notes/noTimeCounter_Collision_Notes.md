# 从 CPU 版 `noTimeCounter.C` 看 DSMC 碰撞模块的 GPU 并行化思路

> 源码参照：`hyStrath` / `dsmcFoam+` — `src/lagrangian/dsmc/collisionPartnerSelection/derived/noTimeCounter/noTimeCounter.C` (`noTimeCounter::collide()`)

`noTimeCounter.C` 是基于 CPU（MPI）的 NTC（No Time Counter）碰撞模块实现。通过拆解其碰撞主循环，可以为开发 GPU 并行 DSMC 碰撞核函数（如 SPARTA/Kokkos 方案）提供直接的算法模板与避坑思路。

---

## 1. 核心变量与并行粒度：为什么按“单元”而不是按“粒子对”并行？

在 `noTimeCounter::collide()` 中，主循环通过 `forAll(cellOccupancy, cellI)` 遍历所有网格单元：

- `cellI`：当前正在处理的网格单元编号；
- `cellParcels`（`cellOccupancy[cellI]`）：当前单元内包含的模拟粒子指针列表（`DynamicList<dsmcParcel*>`）；
- `nC`（`cellParcels.size()`）：当前单元内的模拟粒子数量（仅当 `nC > 1` 时才进入碰撞抽样流程）。

### GPU 并行粒度的选择
- **同一单元内部不可多线程并行**：在一个单元内部，NTC 算法需要循环抽取 `nCandidates` 对候选粒子（`candidateP`、`candidateQ`）进行碰撞判定。如果同一个单元由多个 GPU 线程同时处理，不同碰撞对可能抽中**同一个粒子**；碰撞发生后会修改粒子速度，并发读写会导致粒子速度被互相覆盖、计算结果失真。
- **不同网格单元之间完全可并行**：各个网格单元内的碰撞相互独立、互不干扰。因此 GPU 端最自然的并行映射方式是：**一个 GPU 线程（或线程块）负责一个网格单元 `cellI`**。

---

## 2. 数据结构迁移：从 `DynamicList` 指针到扁平索引

CPU 版中 `cellOccupancy` 的类型为 `List<DynamicList<dsmcParcel*>>`，依赖动态数组和粒子指针。移植到 GPU 时需要做两项关键改造：

1. **去掉指针与动态扩容**：GPU 显存中不支持 `DynamicList` 的动态 `append`/扩容，且 CPU 端指针在 GPU 上无效；应改为连续存放的粒子大数组 + 二维/扁平整型索引表（例如 SPARTA Kokkos 中的 `d_particles` 与 `d_plist(icell, i)`）。
2. **随机数生成器隔离**：CPU 版通过 `cloud_.randomLabel(...)` 抽样；GPU 上成千上万个线程同时抽样时，必须为每个线程分配独立的随机数状态（如 `rand_pool.get_state()` / `free_state()`），避免全局随机数状态发生竞争。

---

## 3. 全局统计与归约（Reduction）

碰撞过程中需要统计全场的候选碰撞数 `collisionCandidates` 与实际碰撞数 `collisions`。如果所有 GPU 线程直接对同一个全局计数器执行 `+1`，会发生**数据竞争（写覆盖导致计数丢失）**。

CPU 版（MPI）采用的是**“各进程先局部累加，最后统一归约”**的思路：

```cpp
reduce(collisions, sumOp<label>());
reduce(collisionCandidates, sumOp<label>());
```

对应到 GPU 开发中，有两种等价处理方式：
- **局部累加 + 并行归约（如 `Kokkos::parallel_reduce`）**：每个线程维护私有的局部计数，核函数结束时由框架统一归约汇总（无锁竞争，适合高频计数）；
- **原子操作（如 `Kokkos::atomic_inc`）**：在碰撞发生频率较低时，通过硬件原子加保证多线程并发写入不丢数。

---

## 4. 子网格加速结构：`subCells(8)` 的线程私有化问题

为了优先让空间位置相近的粒子配对碰撞，代码以单元中心 `cC` 为界，将当前单元进一步划分为 8 个等分象限子网格（`List<DynamicList<label>> subCells(8)`）：

```cpp
label subCell = pos(relPos.x()) + 2*pos(relPos.y()) + 4*pos(relPos.z());
```

在 CPU 单线程循环中，`subCells(8)` 定义在 `forAll(cellOccupancy, cellI)` 外部，每次处理新单元前只需调用 `subCells[i].clear()` 清空并**复用同一个临时容器**。

### 移植到 GPU 时的注意事项
- 绝对不能让所有 GPU 线程共用这一个 `subCells(8)`，否则多个单元同时往里面写入和清空会造成严重的数据竞争；
- GPU 版本需要**去掉动态容器**，改为每个线程私有的固定大小数组，或者在显存中预先分配好按单元/子网格展开的扁平偏移结构。
