"""Dynamic VRAM accounting via NVML.

Queries available device memory and derives the state-store capacity from it.
"""

from __future__ import annotations

import os

import torch

try:  # nvidia-ml-py installs the ``pynvml`` module.
    import pynvml
except Exception:  # noqa: BLE001 - fall back to torch.cuda.mem_get_info
    pynvml = None

_NVML_READY = False
_NVML_HANDLES: dict[int, object] = {}


def margin_bytes() -> int:
    """Bytes deliberately left free as an OOM working margin."""
    return int(float(os.environ.get("GRIDPIPE_VRAM_MARGIN_MB", "192")) * 1024 * 1024)


def _nvml_free_bytes(device_index: int) -> int | None:
    """Return NVML free memory for one device, or None if unavailable."""
    global _NVML_READY
    if pynvml is None:
        return None
    try:
        if not _NVML_READY:
            pynvml.nvmlInit()
            _NVML_READY = True
        handle = _NVML_HANDLES.get(device_index)
        if handle is None:
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            _NVML_HANDLES[device_index] = handle
        return int(pynvml.nvmlDeviceGetMemoryInfo(handle).free)
    except Exception:  # noqa: BLE001 - profiling/driver variants may reject NVML
        return None


def free_bytes(device: torch.device) -> int:
    """Return current free device bytes, preferring NVML."""
    if device.type != "cuda":
        return 0
    index = device.index if device.index is not None else torch.cuda.current_device()
    nvml_free = _nvml_free_bytes(int(index))
    if nvml_free is not None:
        return nvml_free
    try:
        free, _total = torch.cuda.mem_get_info(int(index))
    except Exception:  # noqa: BLE001 - unsupported memory query
        return 0
    return int(free)


def cached_bytes() -> int:
    """Return PyTorch's currently cached (reusable) device bytes."""
    try:
        return max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
    except Exception:  # noqa: BLE001 - unsupported memory query
        return 0


def state_capacity_bytes(device: torch.device, state_bytes: int) -> int:
    """Bytes the state store may occupy right now.

    ``free + cached + state`` is the VRAM that is currently available to this
    process either directly free or already held by the state store.  Only
    :func:`margin_bytes` is kept outside the dynamic capacity as an OOM guard.
    """
    if device.type != "cuda":
        return 1 << 60
    return max(0, free_bytes(device) + cached_bytes() + state_bytes - margin_bytes())
