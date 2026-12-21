# MAC-001 · M4 上的 Metal 压缩纹理预检

[研究线](../README.md) · [本机执行单](AGENT_PROMPT.md) · [探针](probe.gd) · [校验器](verify.gd)

用原版 Godot 4.7.2 的 RenderingDevice，检查 M4 机型上的 Metal 后端能否正确采样线性 UNORM 纹理。所有输入由脚本生成，无需游戏资产、模型、Python 或单独的 Metal 工程。

## 运行

在仓库根目录执行。多版本共存时先用 `export GODOT="/Applications/Godot.app/Contents/MacOS/Godot"` 选定可执行文件。

```bash
bash mac/mac001/run.sh test
bash mac/mac001/run.sh run
bash mac/mac001/run.sh verify
```

`test` 检查语法和合成记录的验收逻辑。`run` 在 Mac 本机启动一个小窗口，显式使用 Metal 和 Forward+。工作副本、原始结果和日志保存在 `mac/runs/mac001/session.*/`。只有测试脚本与归档复核使用无窗口模式。已有 `data/` 时只验证，避免覆盖现场。

### 复用已有结果

已运行独立版 `M4-Texture-Probe-2` 时，可将 `run` 换成以下命令。原目录须保留生成结果时的 `probe.gd` 和 `project.godot`，导入时逐一比对 SHA-256。若源文件不同，保留原目录，使用本分支重新运行。

```bash
bash mac/mac001/run.sh import "$HOME/Downloads/M4-Texture-Probe/result.json"
```

## 检查内容

探针先查询采样及线性过滤能力，再为可用格式上传 1024² 到 1² 的完整 11 层纹理。F0 第一列块为红色，其余为蓝色，F1 为绿色，其余层为黄色。计算着色器读回边界左右、边界中心、LOD 1、LOD 0.5、LOD 10 共六个 RGBA 值。24 个标量的最大绝对误差不超过 0.01 才记为 `pass`。

| 格式 | 完整链字节 | 用途 |
|---|---:|---|
| RGBA8 | 5,592,404 | 未压缩对照，必须通过 |
| BC7 与 ASTC 4×4 | 各 1,398,128 | 同字节对照 |
| ASTC 5×5 | 900,080 | 首选压缩档 |
| ASTC 6×6 | 626,288 | 更低码率档 |
| ASTC 8×6 | 467,888 | 扩展检查 |
| ASTC 8×8 | 349,568 | 扩展检查 |

块压缩链逐层按宽高分别向上取整，每块 16 B。这里只计算纹理数据。六组读回覆盖部分采样位置，无法证明所有编码模式正确，也无法推出 Shift XR2 画质、吞吐率或实际显存节省。

## 归档与判读

`MAC-001 VERIFIED` 表示数据完整、校验通过。请分别看两项结果。

- `metal_5x5_and_6x6` 要求 RGBA8、ASTC 5×5 与 6×6 全部通过。
- `metal_bc7_and_astc_4x4` 要求 RGBA8、BC7 与 ASTC 4×4 全部通过。两项独立报告。

`unavailable` 表示后端未报告采样或线性过滤能力，`upload_failed` 表示创建纹理失败，`sample_mismatch` 表示实际读回超差。若对照正常且数据完整，保留上述阴性结果。探针内部退出码 1 对应首项未通过，外层脚本在有效归档通过复核后返回 0。单一后端失败时，不能直接判定硬件缺少该格式。

平台、GPU、版本、对照、管线、缓冲、绑定、哈希或数据结构异常时停止归档。保留现场和报错。校验器只接受 macOS、Metal、Apple M4 系列和官方 Godot 4.7.2 的一致记录。SHA-256 用于复核文件一致性。正式数据必须来自实际设备。

| 文件 | 内容 |
|---|---|
| `data/result.json` | 未修改的探针输出，含设备、驱动、格式能力、误差、状态和退出码 |
| `data/manifest.json` | 协议版本、两项结果、探针、项目配置和原始结果的 SHA-256 |

## 对照资料

- [Apple 的 ASTC 6×6 LDR 像素格式](https://developer.apple.com/documentation/metal/mtlpixelformat/astc_6x6_ldr) 和 [BC 纹理支持查询](https://developer.apple.com/documentation/metal/mtldevice/supportsbctexturecompression)
- [Godot Metal 像素格式映射](https://github.com/godotengine/godot/blob/4.7-stable/drivers/metal/pixel_formats.cpp) 与 [RenderingDevice 接口](https://docs.godotengine.org/en/4.7/classes/class_renderingdevice.html)
