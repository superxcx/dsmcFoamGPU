# 仓库结构与维护

[返回首页](../README.md) · [对比报告](GPU_DSMC_COMPARISON.md)

本仓库是 DSMC GPU 文献与软件设计分析资料库，采用“首页概览 → 横向报告 → 逐篇证据”的结构。Comet 2D/3D 报告已与其他论文笔记统一放入 `notes/`，相关引用同步更新到新位置。

```text
README.md                         首页：路线、性能和关键问题摘要
docs/
  GPU_DSMC_COMPARISON.md           横向分析报告，按问题组织
  THREAD_GRID_MAPPING.md           10 篇全文：网格类型、各算子线程对象与代码依据
  THREAD_MAPPING_EVIDENCE.md       6 篇论文：原文伪代码、代码与线程分配解读
  DSMC_THREAD_MAPPING_REPORT.md    面向汇报的整合版网格与 Kernel 线程映射报告
  REPOSITORY_GUIDE.md              目录、资料边界与维护规则
  assets/thread-evidence/          13 处原文裁剪及逐图来源元数据
  scripts/extract_thread_evidence.py  从已校验 PDF 复现证据图片
  data/
    README.md                     性能表字段、来源和推算公式
    performance.csv               文献性能记录（不含伪造实测）
    thread_grid_mapping.csv        10 篇论文／11 条实现的线程与网格表
notes/                            逐篇阅读笔记
  README.md                       全部笔记与配套资料的统一入口
  Comet_2024_2025_GPU_DSMC_Reading_Notes.md  Comet 2D/3D 主文
  assets/                         原图裁剪、流程图和重绘结果
    comet-2024-2025/               Comet 图片、流程图、来源和裁剪元数据
  data/                           各论文已有的原表／读图／派生数据
    comet-2024-2025/               Comet 强／弱扩展 CSV 与口径说明
  code/comet-2024-2025/            Comet 论文代码节选与说明
  previews/comet-2024-2025.html    Comet 主文的本地网页预览
  archives/comet-2024-2025/        原导入 ZIP 与旧上传说明
  scripts/                        已有图表重建脚本
    build_comet_preview.py        从 Comet 主文更新本地网页预览
papers/                           当前导入的 10 篇论文 PDF，保留原文件名
  README.md                       全文入口与页数
  manifest.json                   DOI、页数、核查位置及 SHA-256
```

## 资料各自负责什么

- **README** 保留可直接浏览的结论和简表；完整方法、条件及争议进入横向报告。
- **横向报告** 明确论文年份；结论链接回笔记、图表、PDF 或 DOI。它不替代逐篇笔记。
- **线程证据页** 将原文代码、伪代码、算法步骤／图与正文分类呈现，附关键行解读。截图可由脚本复现，页码、裁剪坐标与原文件哈希保存在 `sources.json`；没有原文代码的地方不补造代码充当证据。
- **性能 CSV** 保存明确可解释的数值，列出单卡／CPU／强扩展／弱扩展口径、来源、近似属性和限制。空字段表示未报告／不适用。
- **notes** 统一保存全部阅读笔记，见[笔记目录](../notes/README.md)。Comet 主文与其他笔记平级，图片、代码和数据分别归入同名子目录；代码是论文节选，不是可以独立构建的求解器。
- **previews** 是 Markdown 的网页快照。Comet 主文更新后可运行 `python notes/scripts/build_comet_preview.py` 重新生成；图片与下载链接仍指向 `notes/` 下的配套资料。
- **papers** 当前保存 10 篇用户导入的全文，包括新增 CHAOS PIC–DSMC 2018。网格与线程专表已针对相关方法章节核查；完整论文不等于完整求解器源码。原有三个论文子目录的链接已更新到当前文件。
- **archives** 保存原导入 ZIP 和当时的上传说明；旧说明中的独立报告包目录只用于追溯。日常维护 `notes/` 中的主文与配套资料，不在 ZIP 中维护第二份正文。

## 增补一项结果的顺序

1. 在对应逐篇资料中保留 DOI、年份、版本、PDF 页序／印刷页码和图表编号。
2. 记录 GPU 型号与卡数、CPU 基线、网格／粒子数、步数、精度和碰撞模型；不明确的字段保持缺失。
3. 区分原文报告值、读图近似和算术推算。把公式和输入源写入 `docs/data/README.md` 或行内备注。
4. 更新横向报告对应表，再更新首页摘要；不要把后续版本的源码能力套给早年论文。
5. 核对相对链接和图片路径、表格列数、计算公式；存在矛盾时保留原文两个说法及使用口径。

后续实测应新建独立的基准结果目录，保存运行命令、输入、代码 commit、环境与原始日志。文献数据和实测数据应各自说明来源。论文全文、图像与代码节选继续保留原权利边界，此次整理没有增加第三方材料的授权声明。
