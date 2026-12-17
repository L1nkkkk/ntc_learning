# EXP-021B4 · 固定实际渲染相机并恢复回放

[本地执行单](AGENT_PROMPT.md) · [B1～B3 实测](../B1-B3.md) · [原实验设计](../README.md)

**Windows 正式归档已通过。** 四条原生材质轨迹重复采集共 480 帧，逐帧哈希全部一致。[完整报告](../REPORT.md)包含画质、速度和内存。已有归档可直接运行下文的 `verify`。

以下恢复流程适用于 `22dbaba` 中已验收的 B1～B3 和原会话 `4111bad69d94b9e3`。在原 Windows 工作区的仓库根目录执行以下前台命令。原环境未变时不需要重新安装依赖或训练。

```powershell
$py = "ntc_lab/.venv/Scripts/python.exe"
& $py -u pc/exp021b/replay/run_b4.py run
if ($LASTEXITCODE) { throw "retain B4 logs" }
& $py -u pc/exp021b/replay/run_b4.py verify
```

`check` 只校验原档、本机模型和合成相机检查。`run` 已包含这些步骤，且使用与旧队列相同的互斥锁、日志、`status` 和 `pause`。在受 Windows Job Object 管理的会话中保持命令宿主存活。中断后以同一前台命令续跑。`smoke` 是开发测试入口，允许合成模型，永远不会写入正式 data。仅有远端六个文件时可用旧入口复核到 B3，但无法恢复未上传的模型。

## 为什么以前的哈希没有发现错位

原版项目[打开物理插值](https://github.com/godotengine/tps-demo/blob/a82f15448e9b015440d3bbdf5e10801b260c4e9f/project.godot#L193)。[原回放](../level.gd)按渲染帧设置相机，记录的是 `global_transform` 和投影。[Godot 4.7.2 的相机实现](https://github.com/godotengine/godot/blob/ed1daf0bf001b61586d9930840f2f1394092c079/scene/3d/camera_3d.cpp#L104-L108)会把插值变换发到 RenderingServer。[get_camera_transform()](https://github.com/godotengine/godot/blob/ed1daf0bf001b61586d9930840f2f1394092c079/scene/3d/camera_3d.cpp#L273-L279)在插值启用时可返回不同于节点全局姿态的值。仅依靠逻辑相机哈希不足以验证实际成像。冻结 time_scale 也未关闭该开关。

Windows 上的故障出现在第二次原生材质回放，原始反馈为 32/120 帧不同，目标区 26.889 dB。当时尚未进入该镜头的神经解码对照。[新入口](locked.gd)只在本进程中关闭 [SceneTree 物理插值](https://github.com/godotengine/godot/blob/ed1daf0bf001b61586d9930840f2f1394092c079/doc/classes/SceneTree.xml#L291-L295)，并显式将相机设为 OFF。每帧绘制结束读取 Camera3D 变换，检查姿态是否符合轨迹，并将完整变换字节加入视图哈希。遮罩、参考、候选和无读回计时都走同一入口。相机检查属于引擎侧校验，保留独立进程的像素一致性检查。

## 修复验证

下表为 Linux、Godot 4.7.2、软件 Vulkan 的功能检查。每组独立启动两次，各预热 60 帧后采 120 帧。异帧数依调度变化。

| 输入 | 插值 | 两次逻辑相机不一致 | 有效相机不一致 | 图像不一致 |
|---|---|---:|---:|---:|
| 192×108 合成拉远 | 开 | 0 | 90 | 89 |
| 相同合成拉远 | 关 | 0 | 0 | 0 |
| 256×144 TPS 原生材质，正式拉远轨迹 | 关 | 0 | 0 | 0 |

TPS 两份 RGB 文件均有 120 个不同帧，逐字节一致，SHA-256 均为 `80e45ab80a658ff5e211621da5a0b0f56edbffbfcdfaae27760f607f7f218a4a`。该测试支持相机插值的解释。Windows 的旧失败帧未上传。RTX 5060 Ti 的 2560×1440 正式复测结果已独立[归档](../data/b4/manifest.json)。

## 数据隔离

- 原始实验源码及前缀文件保持不动。按 B3 收据校验 B1～B3，逐份核对 30 个 B2 和 12 个原尺寸 B3 模型的 BC7、FP16 以及本机验收记录。其余 22 份 B3 只供离线分析。
- 独立补丁有自己的源码指纹，写入 `manifest.replay` 和 `raw.replay_id`。新缓存位于原会话的 `replay/<版本哈希>/`，不读取旧 `b4/` 的片段或计时。先跑最早失败的 native-pull-af1，旧 pan 也重采，发布时恢复原顺序。
- 正式运行仍要求 repeat ≥ 45 dB、imported ≥ 35 dB。保留全部 10 组画质、12 轮 × 3 方案，每轮 4 个镜头各计 300 帧。先走原版完整验证，再复核新增相机证据，成功后才发布 `data/b4/manifest.json` 和 `data/b4/raw.json`。不得用 smoke 或旧结果代替。
