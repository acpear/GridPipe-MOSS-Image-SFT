"""Fused elementwise kernels for DiT activation chains.

Triton kernels fuse SiTU and half-split RoPE, with eager PyTorch fallbacks for
unsupported devices and layouts.
"""

from __future__ import annotations

import os
from typing import Any

import torch

# Keep Triton's BF16 fusion behavior explicit (silences its 3.9 compatibility warning).
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

try:
    import triton as _triton
    import triton.language as _tl
    from triton.language.extra import libdevice as _libdevice
except Exception:  # noqa: BLE001 - keep an eager fallback for CPU-only torch
    _triton = None
    _tl = None
    _libdevice = None

triton: Any = _triton
tl: Any = _tl
libdevice: Any = _libdevice
# Triton kernels are selected whenever Triton and CUDA are available. Profiling
# and production run the same path. Under Nsight Systems, use
# tools/nsys_profile.sh to shadow /usr/bin/file and avoid the injection stall.
_TRITON_AVAILABLE = (
    os.environ.get("GRIDPIPE_USE_TRITON", "1") != "0"
    and triton is not None
    and tl is not None
    and libdevice is not None
)


def _situ_eager(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Eager SiTU fallback."""
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (
        25.0 * torch.tanh(hidden / 25.0)
    )


def _rotate_eager(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Eager half-split RoPE fallback."""
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


if _TRITON_AVAILABLE:

    @triton.jit
    # Triton JIT kernels cannot carry Python annotations: Triton resolves
    # annotation names inside its own globals.  The typed launch wrappers below
    # document and validate the contract.
    def _situ_kernel(
        h_ptr,
        g_ptr,
        out_ptr,
        n_rows,
        dim,
        h_row_stride,
        g_row_stride,
        BLOCK: tl.constexpr,
    ):
        """Compute SiTU over one contiguous row chunk at a time."""
        row = tl.program_id(1)
        cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < dim
        h_off = row * h_row_stride + cols
        g_off = row * g_row_stride + cols
        hidden = tl.load(h_ptr + h_off, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(g_ptr + g_off, mask=mask, other=0.0).to(tl.float32)
        out = (4.0 * libdevice.tanh(gate * 0.25) * tl.sigmoid(gate)) * (
            25.0 * libdevice.tanh(hidden * 0.04)
        )
        tl.store(out_ptr + row * dim + cols, out, mask=mask)

    @triton.jit
    def _rotate_kernel(
        x_ptr,
        rope_ptr,
        out_ptr,
        n_heads,
        head_dim,
        n_tokens,
        BLOCK: tl.constexpr,
    ):
        """Apply the same half-split RoPE rotation as ``_rotate_eager``."""
        row = tl.program_id(0)
        token = (row // n_heads) % n_tokens
        half = head_dim // 2
        pair = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = pair < half
        x_base = row * head_dim
        r_base = token * head_dim
        a = tl.load(x_ptr + x_base + pair, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(x_ptr + x_base + half + pair, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(rope_ptr + r_base + pair, mask=mask, other=0.0).to(tl.float32)
        cos = tl.load(rope_ptr + r_base + half + pair, mask=mask, other=0.0).to(
            tl.float32
        )
        first = a * cos - b * sin
        second = b * cos + a * sin
        tl.store(out_ptr + x_base + pair, first, mask=mask)
        tl.store(out_ptr + x_base + half + pair, second, mask=mask)


def fused_situ(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Return ``situ(hidden, gate)`` using one fused Triton kernel when possible."""
    if (
        not _TRITON_AVAILABLE
        or not hidden.is_cuda
        or hidden.shape != gate.shape
        or hidden.ndim < 2
        or hidden.dtype != torch.bfloat16
        or gate.dtype != hidden.dtype
        or hidden.stride(-1) != 1
        or gate.stride(-1) != 1
    ):
        return _situ_eager(hidden, gate)

    dim = int(hidden.shape[-1])
    rows = int(hidden.numel() // dim)
    if rows == 0:
        return hidden.clone()
    h_stride = int(hidden.stride(-2))
    g_stride = int(gate.stride(-2))
    # A batch > 1 is only supported when the flattened row stride is regular.
    if (
        hidden.ndim == 3
        and hidden.shape[0] > 1
        and (
            hidden.stride(0) != hidden.shape[1] * h_stride
            or gate.stride(0) != gate.shape[1] * g_stride
        )
    ):
        return _situ_eager(hidden, gate)

    out = torch.empty(hidden.shape, dtype=hidden.dtype, device=hidden.device)
    block = 1024
    grid = (triton.cdiv(dim, block), rows)
    _situ_kernel[grid](
        hidden, gate, out, rows, dim, h_stride, g_stride, BLOCK=block, num_warps=4
    )
    return out


def fused_rotate(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Return the half-split RoPE rotation using one fused Triton kernel when possible."""
    if (
        not _TRITON_AVAILABLE
        or not x.is_cuda
        or x.ndim != 4
        or x.dtype != torch.bfloat16
        or x.stride(-1) != 1
        or rope.ndim != 3
        or rope.shape[-1] != x.shape[-1]
        or rope.shape[1] != x.shape[1]
        or rope.stride(-1) != 1
    ):
        return _rotate_eager(x, rope)

    batch, n_tokens, n_heads, head_dim = (int(v) for v in x.shape)
    half = head_dim // 2
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    block = 64
    # Grid Y is limited to 65535 on CUDA; put the large row dimension on X.
    grid = (batch * n_tokens * n_heads, triton.cdiv(half, block))
    _rotate_kernel[grid](
        x,
        rope,
        out,
        n_heads,
        head_dim,
        n_tokens,
        BLOCK=block,
        num_warps=2,
    )
    return out
