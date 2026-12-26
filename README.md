# GridPipe

[中文](README.zh-CN.md)

GridPipe-MOSS-Image-SFT, a compact, in-process MOSS-Image-SFT runner built on a row-major operation graph: paired cond/uncond weight sharing, dynamic VRAM budgeting, Triton-fused SiTU/RoPE, prompt caching, tiled VAE, resumable snapshots, and configurable batching.

One row is one operation; rows are executed row-major so weights are loaded once and shared by all active lanes. The package lives directly under `src/gridpipe/`.

## Run

Run from the repository root:

```bash
export MOSS_IMAGE_DIR=/path/to/MOSS-Image-SFT
uv run python work.py                 # edit the task list in work.py first
uv run python work.py --single-step   # one new denoise step (profiling)
uv run python work.py --max-new-steps 3
uv run python work.py --no-resume
uv run python work.py --no-progress
```

`--model-dir` overrides the environment variable. Other useful flags: `--max-lanes` (default 16), `--max-batch-area` (default 16 Mpx), `--snapshot-keep` (default 1), `--state-dir`, `--images-dir`.

## Module map

| file | responsibility |
|---|---|
| `work.py` | user task list and CLI |
| `src/gridpipe/task.py` | `Task` dataclass, validation, seed derivation |
| `src/gridpipe/engine.py` | engine: paired cond+uncond scheduling/batching |
| `src/gridpipe/runtime.py` | paired cond+uncond lanes, prompt/snapshot/VAE dispatch |
| `src/gridpipe/executor.py` | row executor with lane-level skip-layer pass-through |
| `src/gridpipe/vram.py` | NVML-backed dynamic VRAM accounting (nvidia-ml-py) |
| `src/gridpipe/graph.py` | `Row`/`Graph`, `WeightStore`, host-tier row runner |
| `src/gridpipe/kernels.py` | fused Triton SiTU and RoPE kernels with eager fallback |
| `src/gridpipe/dit.py` | DiT row graph (MOSS image transformer) |
| `src/gridpipe/text.py` | Qwen3.5 text-encoder row graph |
| `src/gridpipe/vae.py` | VAE decoder and memory-bounded tiled decode |
| `src/gridpipe/guidance.py` | CFG/SLG join and Euler step |
| `src/gridpipe/prompting.py` | tokenizer/chat-template helpers |
| `src/gridpipe/scheduler.py` | flow-matching sigma/timestep schedule |
| `src/gridpipe/progress.py` | terminal progress bar |

## Notes

- Prompts are deduplicated inside a batch and cached persistently; the cache key includes prompt text, max sequence length, model directory and text encoder/tokenizer file metadata. Seed/UUID never changes text embeddings.
- The engine runs cond and uncond together in one full DiT pass so the same layer weights are loaded once; uncond skip layers are still honored via lane-level pass-through.
- State snapshots are written per completed denoise step (`tasks/<uuid>/step_*.pt`); `--snapshot-keep 1` keeps only the latest step.
- Large images use the tiled VAE path; batches are capped by both pixel area and lane count (16) to bound VRAM and per-lane overhead.
- The GPU state budget is dynamic: `src/gridpipe/vram.py` queries NVML (`nvidia-ml-py`) on demand and uses current free VRAM + reusable PyTorch cache + current GPU state minus a configurable safety margin (`GRIDPIPE_VRAM_MARGIN_MB`). State spill remains only as a last-resort OOM guard; set `GRIDPIPE_VRAM_DEBUG=1` to print it.
- Fused Triton kernels accelerate SiTU and RoPE. The same kernels are used in normal runs and under Nsight. The first Triton call invokes Python's `platform.libc_ver()`, which runs `/usr/bin/file`; Nsight's injection breaks that utility's seccomp policy (Nsight Systems 2025.5 known issue). Profile through `tools/nsys_profile.sh`, which shadows `file` in PATH, or launch the GUI with `PATH=tools/nsys_shims:$PATH`; application code is unchanged. `GRIDPIPE_USE_TRITON=0` is an explicit manual eager fallback for A/B testing.
- Progress is printed on stderr. Profiling tools live under `tools/`.
- `setup_nsight_permissions.sh` configures the local Nsight permissions helper.
- For Nsight Systems use `tools/nsys_profile.sh` (CLI) or launch the GUI with `PATH=$PWD/tools/nsys_shims:$PATH nsys-ui`; the `file` shim works around the Nsight 2025.5 seccomp known issue: https://archive.docs.nvidia.com/nsight-systems/2025.5/ReleaseNotes/
