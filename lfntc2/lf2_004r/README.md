# LF2-004R　续训后的 Sponza 回放

[论文版，含直接 BC7 配对数据](../paper/README.md) · [大众版博客](../lf2_004/BLOG.md) · [技术详版](../lf2_004/BLOG-TECHNICAL.md) · [五个机位的原图与成品](data/screenshots/) · [逐帧结果](analysis/frames.csv) · [打包工具](../lf2_004/article/pack.py)

本轮用 16 份已有成品回放，未训练新模型。[归档 ae095b7](https://github.com/L1nkkkk/ntc_learning/commit/ae095b72564755ec97f38b19fb85310047e8ce33) 含 30 张 PNG 及逐帧误差。交互版另取 [EXP-026](https://github.com/L1nkkkk/ntc_learning/tree/35bf84c43e1f7e5fd29967cf7b349fffa491ab2d/pc/exp026) 的 15 张历史图。两轮相机姿态、参考和遮罩的像素哈希逐帧相同。历史方案的训练步数、采样和编码流程都有变化。

| 图像标识 | 来源与标签 | 部署字节 / 材质 | 漫游 | 留出路线 |
|---|---|---:|---:|---:|
| b0_full | LF2-004 · full-s6000-alc | 1,756,026 | 43.161 | 43.536 |
| b0_full_joint | LF2-004 · full-joint-alc | 1,756,026 | 43.053 | 43.427 |
| b0_matched | LF2-004 · match-joint-alc | 1,403,626 | 38.821 | 39.108 |
| shift_xr2 | LF2-003 · joint-alc | 1,407,132 | 41.619 | 42.168 |

前两行共用同一双链 Shader。博客默认对照为第一行和第四行。第二行和第四行是相同联合量化流程的对照。每条路线对 60 帧的四材质目标区累加 RGB8 平方误差与像素数，MSE 为前者除以三倍像素数，再以 255 为峰值算 PSNR，单位为 dB。实测排序在两条路线的所有帧上保持一致。没有进行新一轮 GPU 计时或主观盲测。

## 核对和复算

在完整的 `lfntc2` 工作树中使用原 Python 环境，读取 LFS 实物后执行以下命令。图像复核使用 NumPy 和 Pillow。第二条 Python 命令复用 LF2 原生读回分析模块。

```bash
git lfs pull --include="lfntc2/lf2_004r/data/screenshots/**"
python lfntc2/lf2_004r/analyze.py
python lfntc2/lf2_004/article/derive.py
```

[analyze.py](analyze.py) 核对历史模型 ID、材质绑定、着色器常量哈希、尾图及拍摄信息，独立解码 30 张静帧，按 29 类像素复算平方误差。两条动态路线只归档了逐帧哈希、覆盖数与误差记录，复核包括相机、参考重复性和分项求和。动态像素未上传，不能从静帧重建运动视频。

- [replays.csv](analysis/replays.csv) 记录单机位、两条路线及五组静帧合并的 PSNR。`stills_pooled` 按所有像素合并，与 EXP-026 里五机位 dB 等权平均的口径不同。时间误差取同一屏幕位置、相邻帧同一材质的残差变化，没有做运动补偿。
- [buckets.csv](analysis/buckets.csv) 和 [contributions.csv](analysis/contributions.csv) 按材质和 LOD 拆解单链相对完整双链的平方误差净额。格子的贡献率为该格的差额除以整段差额。博客图选择净额为正的三组记录。单独的石雕机位净额为负。
- [estimates.csv](analysis/estimates.csv) 用相同遮罩下的分材质误差进行组合估计。假定可见性与其他材质的结果不随组合而变。仅全双链和全单链两个端点是本次相应整套方案的直接回放。

## 博客发布

[联网版 HTML](../lf2_004/article/index.html) 按机位从 GitHub 读取原图。要生成无需外部图片服务的版本，另备一份检出到 `35bf84c43e1f7e5fd29967cf7b349fffa491ab2d` 的 PC 工作树，以下示例称为 `../pc-copy`。该目录也要有 EXP-026 的 LFS 原图。

```bash
git -C ../pc-copy lfs pull --include="pc/exp026/data/screenshots/**"
python lfntc2/lf2_004/article/pack.py ../pc-copy/pc/exp026/data LFNTC-XR2.html
python lfntc2/lf2_004/article/pack.py ../pc-copy/pc/exp026/data public-xr2 --site
```

单文件适合离线阅读。发布时把 `public-xr2` 下的 `index.html` 与 `frames/` 一起放到静态站点，页面按机位加载本地图片数据。以 `?embed=1` 打开同一文件可只显示滑动对比组件。保留场景署名及[许可链接](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/6927e3f720516e33929f0361d564a2c075f4b3d2/Models/Sponza/README.md#legal)。
