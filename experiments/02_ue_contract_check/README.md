# 02 UE 侧契约实测（C 方案：不改引擎源码）

在真实 UE 编辑器进程里验证：训练端导出的 `network_data.npz` + DDS 能被 UE 侧
解析，且其部署契约（`inference_spec`）与 `SR_Base/metadata.json` 一致。

**这是「UE 侧读得懂产物」的实测，不是「在 UE 里实时渲染 FNTC 材质」。**
没有改引擎源码、没有编译插件、没有实现 neural decode。实时渲染属于 A / B 方案。

## 1. 为什么能不改引擎源码

- 本机 `../UE/UE_5.5.4/` 是完整 UE 5.5.4 源码引擎，已有编译好的
  `Engine/Binaries/Win64/UnrealEditor-Cmd.exe` 和 `PythonScriptPlugin`
  （`-run=pythonscript` commandlet）。
- 用一个**系统临时目录里的空工程**跑脚本：
  `%TEMP%/ntc_ue_probe/ntc_probe.uproject`，只把 `EngineAssociation` 指向
  `UE_5.5.4` 并启用 `PythonScriptPlugin`。UE 生成的 `Intermediate/`、
  `Saved/`、`Content/` 都落在 temp 里，**不碰 `../UE/Unreal Projects/` 里任何现有工程**。
- UE 内嵌 Python 是 3.11.8，**没有 numpy / PIL / 第三方包**，所以脚本用纯标准库
  （`zipfile` + `struct` + `ast` + `array`）自己解析 npz（zip 里的 .npy）和 DDS 头。

## 2. 文件

| 文件 | 用途 |
|---|---|
| `ue_contract_check.py` | 在 UE 进程里运行的校验脚本 |
| `ue_contract_report.json` | 完整报告（字段、spec、DDS、sha256、每项校验） |
| `ue_contract_report.txt` | 人类可读摘要 |
| `build_deps/ue_contract_check.log` | UE 命令行输出 |

临时工程描述文件（非本仓库内容，仅记录）：

```json
{
    "FileVersion": 3,
    "EngineAssociation": "C:\\Users\\linkkzhu\\Desktop\\Projs\\UE\\UE_5.5.4",
    "Plugins": [ { "Name": "PythonScriptPlugin", "Enabled": true } ]
}
```

## 3. 复现

```powershell
$exe    = 'C:\Users\linkkzhu\Desktop\Projs\UE\UE_5.5.4\Engine\Binaries\Win64\UnrealEditor-Cmd.exe'
$proj   = 'C:/Users/linkkzhu/AppData/Local/Temp/ntc_ue_probe/ntc_probe.uproject'
$script = 'C:/Users/linkkzhu/Desktop/Projs/ntc_learning/experiments/02_ue_contract_check/ue_contract_check.py'
$log    = 'C:/Users/linkkzhu/Desktop/Projs/ntc_learning/build_deps/ue_contract_check.log'

& $exe $proj '-run=pythonscript' "-Script=$script" `
    '-unattended' '-nop4' '-nosplash' '-nosound' '-forcelogflush' `
    2>&1 | Out-File -FilePath $log -Encoding utf8
```

`commandlet` 会把 `-Script=` 当作 `.py` 文件路径加载（`FPythonScriptPlugin`
检测 `.py` 后走 `RunFile`）。脚本自己按 `__file__` 定位 workspace，产物写到
`results/02_ue_contract_check/`，有硬校验失败就 `SystemExit(1)`。

只想快速验证脚本逻辑（不启动 UE）也可以直接干跑，唯一「失败」会是
`import unreal`：

```powershell
.\.venv\Scripts\python.exe experiments\02_ue_contract_check\ue_contract_check.py
```

## 4. 检查项（共 52 项硬校验）

对每个训练 run：

1. `import unreal` 成功 —— 确实在 UE 编辑器进程里（`get_engine_version()`）。
2. `network_data.npz` 完整解析（zip CRC + 每个 `.npy` 头），列出所有字段。
3. `inference_spec`（npz 里的 JSON 字符串）合法，且与 npz 内部自洽：
   `info[0] == len(grids)`、`decoder_output_bias` 长度 == `output_channels`、
   `network` 权重非空。
4. **UE 部署契约**：`SR_Base/metadata.json` 与 `inference_spec.super_resolution.codec`
   逐项一致 —— `normal_encoding`、`decoded_normal_encoding` vs `spec.normal_encoding`、
   `formats`、`size` vs `base_resolution`。这是 `experiments/01_full_pipeline` 修复的契约。
5. **DDS 头**：每张 `feature_grid_*_bc1_0.dds` 的宽高 / mip 数 / BC1 格式与
   `inference_spec.grids` 对齐；SR base 的 `Diffuse/Normal/Romsd.dds` 格式与
   `metadata.formats`（BC7 / BC5 / BC1）对齐。
6. 所有消费文件的 sha256，供字节级复现。
7. 额外观察：用 `AssetImportTask` 把 BC1 latent DDS 交给 UE 的导入管线，
   尝试回读 `Texture2D` 尺寸与 `sRGB` 标志（FNTC 要求 latent 关 sRGB）。

覆盖三个 run：完整 pipeline（xy）、完整 pipeline（xyz）、冒烟（SR 关闭）。

## 5. 实测结果（2026-12-03）

```
engine=5.5.4-0+UE5   python=3.11.8
passed=52  failed=0
LogPythonScriptCommandlet: Python script executed successfully
LogInit: Success - 0 error(s), 0 warning(s)
```

UE 启动到退出约 26 秒（首次 73 秒，含冷启动 / DDC）。

关键结论：

| run | 字段数 | bias / output_channels | metadata.normal_encoding | decoded | codec.normal_encoding | SR base |
|---|---|---|---|---|---|---|
| `01_full_pipeline` (xy) | 31 | 10 / 10 | xy | xy | xy | BC7/BC5/BC1 @512 |
| `01_full_pipeline_xyz` | 31 | 11 / 11 | **xy** | xyz | xy | BC7/BC5/BC1 @512 |
| `00_env_setup` (冒烟) | 18 | 10 / 10 | — | — | — | SR 关闭，无 SR_Base |

- `xyz` 那行是重点：压缩纹理存 `xy`、解码回 `xyz`，两处契约都写 `xy`，
  UE 侧不会拿错编码去解 BC5 法线。
- 所有 latent DDS：1024×1024、mips=1、BC1；SR base DDS：512×512、
  BC7 / BC5 / BC1，与 `inference_spec` 完全对齐。
- UE 的 Interchange 导入管线确实处理了 BC1 latent：
  `LogInterchangeEngine: Interchange start importing source [feature_grid_0_bc1_0.dds]`
  → `Interchange import completed`，0 error。

**一处如实记录的限制**：headless commandlet 下 `AssetImportTask` 的
`imported_object_paths` 为空、`Content/` 里没有落地 `.uasset`，因此没能回读到
`Texture2D` 尺寸和 `sRGB` 标志。这是 UE 异步导入在 commandlet 里的行为，不是
产物格式问题（日志显示导入本身成功）。要在真实编辑器 GUI 里拖入 DDS 才能拿到
资产对象并手动关闭 sRGB —— FNTC README 明确要求 latent 纹理 `sRGB = false`。

## 6. 没做什么 / 下一步

- 没有实时材质渲染、没有 `NeuralTextureGroupSample` 节点、没有 neural decode。
- 没有改 `../UE/` 里的引擎源码或任何现有工程，也没有编译任何 C++。
- 上一轮调查确认：`5.5.1-FNTC` 的 UE 插件（2026-03）与训练端 HEAD（2026-11）
  导出格式不兼容，所以「直接拖进去跑」仍然不通。接下来要么：
  - **A**：写导出转换器把模型降级成插件格式，再把插件 + 10 处引擎源码改动
    移植到 5.5.4 增量编译；
  - **B**：不动旧插件，按 `inference_spec` 在 UE 侧实现新推理
    （SR base + tile CNN + BC1 latent）。
- 两者都需要动 `../UE/` 工作区（那是「智图 SDK」另一个项目，有 `AGENTS.md`
  规范），动手前需要用户授权。

## 7. 产物

```
results/02_ue_contract_check/ue_contract_report.json   完整报告（34 KB）
results/02_ue_contract_check/ue_contract_report.txt   摘要（52 项逐条）
build_deps/ue_contract_check.log                      UE 命令行输出
```

`results/` 已被 `.gitignore` 忽略；`third_party/NeuralTextureTraining` 状态为空，未被改动。
