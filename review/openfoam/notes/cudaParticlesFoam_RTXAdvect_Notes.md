# `cudaParticlesFoam` + `RTXAdvect` GPU 粒子追踪源码研读笔记

> **对应源码位置（本地）**：
> - `initCuda.H` / `advect.H`
> - `third_party/RTXAdvect/optix/OptixTetQuery.cpp`
> - `third_party/RTXAdvect/optix/optixQueryKernel.cu`
> - `third_party/RTXAdvect/query/RTQuery.cu`

---

## 一、整体架构：为什么把 OpenFOAM 网格全切成四面体？

OpenFOAM 支持六面体、棱柱、任意多面体等非结构化网格，每个网格的面数、顶点数都不统一，GPU 很难用固定步长的扁平数组高效存储和索引。

`cudaParticlesFoam` 的做法是在初始化阶段统一将网格剖分成**四面体**：
* **切分方式（以正方体/六面体为例）**：正方体有 6 个正方形面，每个面沿对角线切成 2 个三角形，共 12 个表面三角形；取正方体体心，分别与这 12 个三角形连线，就构成 12 个四面体（即 `initCuda.H` 中的 `int tetsPerCell = 12;`）。
* **数据规整化**：切好后，每个四面体固定只有 **4 个顶点（`vec4i`）** 和 **4 个邻接面（`vec4i`）**，装入 `hostTetMesh` 后通过 `devMesh.upload(*hostTetMesh)` 一次性上传到 GPU 显存。
* **为什么适合 GPU / 光追**：四面体是 3D 重心坐标追踪和拆成三角形喂给 NVIDIA 光追硬件（RT Core）的最简几何单元，内存布局高度规整。

---

## 二、建 BVH 树：为什么存“去重三角形面”而不是四面体？

上传网格后，初始化阶段会调用 `OptixQuery` 建一棵两级 BVH 树（`faces` 底层几何加速结构 GAS + `faceBVH` 顶层实例加速结构 IAS，底层调用 `optixAccelBuild`）。

**关键设计：BVH 里存的不是四面体，而是拆出来的三角形面。**
原因在于 NVIDIA 显卡的光追硬件（RT Core）和 OptiX **只原生支持“射线与三角形求交”**，不直接支持四面体。

### 1. 四面体拆面与手性统一（`SharedFacesBuilder`）
在 `OptixTetQuery.cpp` 中，对每个四面体取 4 个顶点 `A, B, C, D`（即 `index.x/y/z/w`）：
1. **统一朝向**：先用叉乘算出底面法向，再用点乘计算四面体有向体积：
   $$\text{volume} = \text{dot}(D - A,\; \text{cross}(B - A, C - A))$$
   若 `volume < 0`，说明顶点绕序反了，直接交换前两个顶点编号 `std::swap(index.x, index.y)`。这一步不改变任何点的空间位置，而是把三角形的绕圈顺序（顺/逆时针）统一掰正，确保后面拆出的 4 个面法向朝向一致。
2. **拆成 4 个三角形（Gmsh 顺序）**：
   每个四面体按“顶点编号对应其正对面”的规则拆出 4 个三角形面（只存 3 个顶点下标，真实 `(x, y, z)` 坐标统一放在 `faceVertexBuffer` 中查表，类型为单精度 `OWL_FLOAT3`）：
   * 0 号面 `(1, 2, 3)` $\rightarrow$ 正对 0 号顶点
   * 1 号面 `(2, 0, 3)` $\rightarrow$ 正对 1 号顶点
   * 2 号面 `(0, 1, 3)` $\rightarrow$ 正对 2 号顶点
   * 3 号面 `(0, 2, 1)` $\rightarrow$ 正对 3 号顶点

### 2. 三角形去重与正反面登记（`front` / `back`）
相邻两个四面体共用同一个三角形面，但绕序相反。为了既**去重省一半内存**，又能在射线打中面时知道粒子在墙的哪一侧，代码对三角形 3 个顶点编号做排序以生成统一的 64 位去重 `key`，并用 `front = !front` 记录每次交换引起的正反面翻转：

```cpp
int front = false;
if (face.x > face.z) { std::swap(face.x, face.z); front = !front; }
if (face.y > face.z) { std::swap(face.y, face.z); front = !front; }
if (face.x > face.y) { std::swap(face.x, face.y); front = !front; }
```

查表合并后，把当前四面体编号登记到该面的对应侧：

```cpp
if (front)
    faceInfos[faceID].front = tetID;
else
    faceInfos[faceID].back = tetID;
```

---

## 三、两阶段定位与追踪：第 0 步 vs 正常时间步

### 阶段 A：第 0 步初始定位（`OptixQuery` 虚拟射线 + `baryQuery`）
在仿真刚开始（`initCuda.H`）时，粒子刚生成，完全不知道自己属于哪个四面体：
1. **粗定位（OptiX 虚拟射线法）**：`queryKernel` 从粒子位置朝固定方向发射一条虚拟射线（`owl::Ray(pos, vec3f(1.f, 1e-10f, 1e-10f), 0.f, self.maxEdgeLength)`），沿着 BVH 树找到最近命中的三角形面；`sharedFacesCH` 根据射线打中正面还是背面（`OPTIX_HIT_KIND_TRIANGLE_FRONT_FACE`），直接查 `faceInfos` 里的 `front` 或 `back` 得到所属 `tetID`。
2. **精定位（`baryQuery`）**：由于 OptiX 使用单精度 `float`，边界附近可能有微小误差，紧接着用双精度 `double` 的 `baryQuery` 再核验修正一次，确保初始 `tetID` 精确无误。

### 阶段 B：每个时间步的 4 步追踪流水线（`advect.H`）
进入主循环后，默认**不再启动 OptiX**，而是走 4 个 CUDA 核函数组成的流水线（先“试走”再提交，保证撞墙前能保留原始起点、旧 `tetID` 与速度）：

1. **`cudaAdvect`（+ `cudaBrownianMotion`）**：计算粒子本步的位移矢量 `d_particle_disps`（此时暂不修改粒子坐标 `d_particles`）。
2. **`RTQuery`（默认调用纯 CUDA `baryQueryDisp` $\rightarrow$ `baryTetSearch`）**：
   * **为什么默认用纯 CUDA 跨面追踪，而不用 OptiX？** 正常时间步长下，粒子一步通常只跨越 0～2 个四面体，顺着重心坐标跳几步比跨框架调用 OptiX 更快，且不依赖 RTX 显卡。*(注：`RTXAdvect` 也保留了 `baryQueryDisp_RTX` 接口，可用于大步长或超过跳数上限时的 OptiX 兜底。)*
   * **跨面追踪原理（`tetBaryCoord`）**：算出目标终点在当前四面体下的 4 个重心坐标权重 $(w_0, w_1, w_2, w_3)$：
     * 若 4 个权重**全都 $\ge 0$**（`reduce_min(bary) >= 0.0`），说明终点仍在当前四面体内，追踪完成；
     * 若存在 **$< 0$** 的权重，用 `arg_min(bary)` 找到负得最厉害的那一项，它对应的就是穿出去的那个面，查邻居表跳进相邻四面体继续判断（最多跳 `50` 步）。
   * **撞墙编码**：若查到该面外侧邻居 `< 0`（到达计算域边界），将结果标记为 **`-(tetID_previous + 1)`**。加 1 再取负是为了避开 `0` 号四面体取负后仍是 `-0 == 0` 的歧义，后续只要 `-(tetID + 1)` 即可还原撞墙前所在四面体。
3. **`RTWallReflect`（调用 `RTreflection` $\rightarrow$ `specularReflect`）**：
   * 仅针对 `tetID < 0` 的撞墙粒子：先解码出撞墙前的 `tetID`，结合撞出的边界面 `faceID`，用 `specularReflect` 按面法向量 `norm` 对终点位置 `P_reflect` 和速度 `u_reflect` 做镜面反射。
   * **反射后继续内部闭环追踪**：算完反弹后并不直接退出，而是留在 `for` 循环里拿着反弹后的 `P_reflect` **再跑一次 `baryTetSearch`**：
     * 一是为了确认反弹后最终落脚的新 `tetID`（`info.tetID >= 0` 即 `break` 跳出）；
     * 二是为了处理在拐角处弹一次后又撞到另一面墙的情况，继续接力反弹（上限 `10` 次）。
   * 跳出循环后，将净位移 `P_disp = P_reflect - P`、新速度 `u_reflect` 和新 `tetID` 写回显存。
4. **`cudaMoveParticles`**：按最终确认安全的位移正式更新 `d_particles` 坐标，结束本时间步。

---

## 四、面向 OpenFOAM GPU-DSMC 的移植思考与改造点

把第 2/3 部分学的 **SPARTA 碰撞** 与本部分的 **RTXAdvect 追踪** 结合起来时，有两处关键衔接需要特别注意：

1. **追踪用四面体，碰撞必须映射回 OpenFOAM 原网格 `cellI`**：
   * 粒子移动完成后，应通过 `tetID -> cellI` 映射表（`O(1)` 查表，例如 12 个四面体对应同一个原始 `cellI`）转回 OpenFOAM 网格 `cellI` 去建 `d_plist` 并执行 DSMC 碰撞。
   * **原因**：如果直接在细分后的四面体里做碰撞，单个四面体体积缩小为原来的 $1/12$，极易出现单格粒子数不足（$< 2$ 个无法配对或统计涨落剧增），同时会成倍增加 `d_plist` 的显存占用和碰撞/建表开销。
2. **壁面边界条件替换（`RTQuery.cu` 第 165 行 `[TODO]`）**：
   * `cudaParticlesFoam` 目前对所有边界统一执行镜面反射 `specularReflect`；
   * 移植到 DSMC 时，需按 `faceID` 对应的 OpenFOAM 边界补丁类型做区分：壁面改为**漫反射 / Maxwell 气固相互作用**并累计壁面热流/应力，进出口边界则执行粒子删除或边界通量注入。
