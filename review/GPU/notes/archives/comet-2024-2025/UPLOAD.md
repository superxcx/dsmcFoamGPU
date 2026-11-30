# 旧导入包的 GitHub 上传说明（归档）

本说明保留原独立资料包的使用方式，其中 `comet-2d-3d-report` 等目录属于旧包结构。当前仓库已将正文与配套资料整合到 `notes/`，请从[笔记目录](../../README.md)进入，并按[仓库维护说明](../../../docs/REPOSITORY_GUIDE.md)管理；下文不作为当前目录结构的操作指引。

这是合并后的 2D/3D 报告包，尚未发布到线上。正文是 [README.md](../../Comet_2024_2025_GPU_DSMC_Reading_Notes.md)，GitHub 打开这个目录时会直接显示它。

## 新建独立仓库

1. 解压资料包，打开 `comet-2d-3d-report` 文件夹。
2. 在 GitHub 新建空仓库，名字可用 `comet-2d-3d-report`，先不自动添加 README。
3. 点击空仓库页面的 **uploading an existing file**；已有文件的仓库使用 **Add file → Upload files**。
4. 将本文件夹**里面的所有文件和子文件夹**一起拖入，提交保存。

上传后，仓库顶层应直接看到 README.md、assets、code 等。不要只上传 README，否则图片会缺失；也不要把 ZIP 当作知识库正文上传。

## 放入已有知识库

把整个 `comet-2d-3d-report` 文件夹放到知识库的适当位置，并整体上传。保持内部目录不变，图片和代码链接仍能使用。

如果它位于已有仓库顶层，可以在已有首页添加：

```markdown
[Comet 2D/3D：GPU 实现与强弱扩展分析](comet-2d-3d-report/README.md)
```

## 阅读和维护

- GitHub 直接显示 Markdown、图片和代码，阅读本文不需要开启 GitHub Pages。
- `preview.html` 是本次内容的离线预览，双击即可打开；它是生成时的快照，之后修改 README 不会自动更新它。
- 后续主要修改 README；更新图片时保持相对路径和来源记录一致。
- Mermaid 流程图源码在 `diagrams/execution.mmd`；展示用 SVG 在 `assets/execution.svg`。
- 论文图片和代码的来源见 [SOURCES.md](../../assets/comet-2024-2025/SOURCES.md)。

上传界面操作参考 [GitHub 官方文件上传说明](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)。本包文件较少，可一次上传。
