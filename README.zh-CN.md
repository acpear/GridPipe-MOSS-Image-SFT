# GridPipe

[English](README.md)

GridPipe-MOSS-Image-SFT 是一个紧凑的进程内 MOSS-Image-SFT 运行器，基于行主序操作图：cond/uncond 成对执行并共享权重、动态显存预算、Triton 融合的 SiTU/RoPE、提示词缓存、分块 VAE、可恢复快照和可配置批处理。

每个 row 是一个操作；rows 按行主序执行，因此每个操作的权重只加载一次，并由所有活跃 lane 共享。包位于 `src/gridpipe/` 下。

## 运行

从仓库根目录运行：

```bash
export MOSS_IMAGE_DIR=/path/to/MOSS-Image-SFT
uv run python work.py                 # 先编辑 work.py 中的任务列表
uv run python work.py --single-step   # 只执行一个新的去噪步（用于性能分析）
uv run python work.py --max-new-steps 3
uv run python work.py --no-resume
uv run python work.py --no-progress
```

`--model-dir` 会覆盖该环境变量。其他常用参数：`--max-lanes`（默认 16）、`--max-batch-area`（默认 16 Mpx）、`--snapshot-keep`（默认 1）、`--state-dir`、`--images-dir`。

## 模块

| 文件 | 职责 |
|---|---|
| `work.py` | 用户任务列表与 CLI |
| `src/gridpipe/task.py` | `Task` 数据类、校验与 seed 派生 |
| `src/gridpipe/engine.py` | 引擎：cond+uncond 成对调度与批处理 |
| `src/gridpipe/runtime.py` | 成对 cond/uncond lane、提示词/快照/VAE 调度 |
| `src/gridpipe/executor.py` | 支持 lane 级跳过层 pass-through 的行执行器 |
| `src/gridpipe/vram.py` | NVML 动态显存统计（nvidia-ml-py） |
| `src/gridpipe/graph.py` | `Row`/`Graph`、`WeightStore`、host 侧行执行器 |
| `src/gridpipe/kernels.py` | Triton 融合的 SiTU 与 RoPE kernel，带 eager 回退 |
| `src/gridpipe/dit.py` | DiT 行图（MOSS 图像 transformer） |
| `src/gridpipe/text.py` | Qwen3.5 文本编码器行图 |
| `src/gridpipe/vae.py` | VAE 解码与内存有界分块解码 |
| `src/gridpipe/guidance.py` | CFG/SLG 合并与 Euler 步进 |
| `src/gridpipe/prompting.py` | tokenizer/chat-template 辅助 |
| `src/gridpipe/scheduler.py` | flow-matching sigma/timestep 调度 |
| `src/gridpipe/progress.py` | 终端进度条 |

## 说明

- 提示词在批内去重并持久化缓存；缓存键包含提示词文本、最大序列长度、模型目录以及文本编码器/tokenizer 文件元数据。Seed/UUID 不改变文本嵌入。
- 引擎在同一次完整 DiT 前向中运行 cond 与 uncond，因此同一层权重只加载一次；uncond 的跳过层仍通过 lane 级 pass-through 生效。
- 状态快照在每次完成的去噪步后写入（`tasks/<uuid>/step_*.pt`）；`--snapshot-keep 1` 只保留最新一步。
- 大图使用分块 VAE 路径；批大小同时受像素面积和 lane 数量（默认 16）限制，以约束显存和每 lane 开销。
- GPU 状态预算动态计算：`src/gridpipe/vram.py` 按需查询 NVML（`nvidia-ml-py`），使用当前空闲显存 + 可复用 PyTorch cache + 当前 GPU 状态减去可配置安全余量（`GRIDPIPE_VRAM_MARGIN_MB`）。状态 spill 仍只作为 OOM 兜底；设置 `GRIDPIPE_VRAM_DEBUG=1` 可打印。
- Triton 融合 kernel 加速 SiTU 与 RoPE；普通运行与 Nsight 下使用相同 kernel。首次 Triton 调用会通过 Python 的 `platform.libc_ver()` 执行 `/usr/bin/file`，Nsight 注入会破坏该工具的 seccomp 策略（Nsight Systems 2025.5 已知问题）。请使用 `tools/nsys_profile.sh` 在 PATH 前加入 `file` shim，或以 `PATH=tools/nsys_shims:$PATH` 启动 GUI；应用代码无需改动。`GRIDPIPE_USE_TRITON=0` 是显式的手动 eager 回退，用于 A/B 测试。
- 进度输出到 stderr。性能分析工具位于 `tools/`。
- `setup_nsight_permissions.sh` 配置 Nsight 权限辅助脚本。
- 使用 Nsight Systems 时，可通过 `tools/nsys_profile.sh`（CLI）或使用 `PATH=$PWD/tools/nsys_shims:$PATH nsys-ui` 启动 GUI；`file` shim 用于绕过 Nsight 2025.5 的 seccomp 已知问题：https://archive.docs.nvidia.com/nsight-systems/2025.5/ReleaseNotes/
