"""FLUX.2 VAE decoder row graph with memory-bounded tiled execution.

The graph implements the diffusers AutoencoderKLFlux2 decode path as rows:
latent normalization and pixel shuffle, post-quant convolution, decoder blocks,
GroupNorm/SiLU, and the final clamp. Full decode runs the complete row graph;
large images use three segments: a mid-block prefix, full-image up blocks, and a
tiled high-resolution region.

Tiled GroupNorm uses full-image per-group statistics and convolutions use
receptive-field halos, giving the same result as full decode up to fp32
rounding. ``decode_vae`` returns the image and diagnostics; ``decode_vae_image``
returns the clamped fp32 image tensor.
"""

from __future__ import annotations

import json
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .graph import Graph, GraphRunner, Lane, Row, RowContext, WeightStore, build_graph

__all__ = [
    "VaeConfig",
    "build_vae_decode_graph",
    "build_vae_decode_rows",
    "build_vae_mid_prefix_graph",
    "build_vae_prefix_graph",
    "decode_vae",
    "decode_vae_image",
    "describe_vae_rows",
    "expected_weight_keys",
    "vae_gpu_segment_rows",
    "vae_mid_keep_state",
    "vae_mid_prefix_row_count",
    "vae_prefix_keep_state",
    "vae_prefix_row_count",
    "vae_tiled_region_rows",
    "vae_weighted_row_keys",
]

# Score-matrix budget before switching to chunked attention.
_ATTN_MATH_SCORE_BYTES = 256 * 1024 * 1024

try:  # torch >= 2.5
    from torch.nn.attention import SDPBackend as _SDPBackend
    from torch.nn.attention import sdpa_kernel as _sdpa_kernel
except Exception:  # noqa: BLE001  # pragma: no cover - torch without SDPA kernel selection
    _SDPBackend = None
    _sdpa_kernel = None


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VaeConfig:
    """FLUX.2 decoder configuration based on ``AutoencoderKLFlux2``.

    Defaults match the MOSS-Image-SFT VAE checkpoint config.
    (``decoder_block_out_channels=(96,192,384,384)``, 32 latent channels,
    32 GroupNorm groups, ``layers_per_block=2`` -> 3 resnets per block).
    """

    decoder_block_out_channels: tuple[int, ...] = (96, 192, 384, 384)
    latent_channels: int = 32
    out_channels: int = 3
    norm_num_groups: int = 32
    batch_norm_eps: float = 1e-4
    group_norm_eps: float = 1e-6
    patch_size: tuple[int, int] = (2, 2)
    layers_per_block: int = 2
    attention_head_dim: int | None = None
    clamp_min: float = -1.0
    clamp_max: float = 1.0
    # Tiling defaults (sizes in image pixels).
    tiled_min_size: int = 1536
    default_tile: int = 256
    default_halo: int = 0

    def __post_init__(self) -> None:
        chans = tuple(int(c) for c in self.decoder_block_out_channels)
        object.__setattr__(self, "decoder_block_out_channels", chans)
        if len(chans) < 3:
            raise ValueError("decoder_block_out_channels needs at least 3 blocks")
        if self.layers_per_block < 0:
            raise ValueError("layers_per_block must be >= 0")
        if self.norm_num_groups < 1:
            raise ValueError("norm_num_groups must be >= 1")
        if self.latent_channels < 1 or self.out_channels < 1:
            raise ValueError("channel counts must be positive")
        if (
            len(self.patch_size) != 2
            or self.patch_size[0] != self.patch_size[1]
            or self.patch_size[0] < 1
        ):
            raise ValueError("patch_size must be a square (f, f) with f >= 1")
        for c in (*chans, self.conv_norm_out_channels):
            if c % self.norm_num_groups != 0:
                raise ValueError(
                    f"channel count {c} not divisible by norm_num_groups={self.norm_num_groups}"
                )
        if self.attention_channels % self.attention_head_dim_resolved != 0:
            raise ValueError(
                f"attention channels {self.attention_channels} not divisible by "
                f"head dim {self.attention_head_dim_resolved}"
            )
        if self.default_tile < 8:
            raise ValueError("default_tile must be >= 8")
        if self.default_halo < 0:
            raise ValueError("default_halo must be >= 0")

    # -- derived architecture facts --------------------------------------
    @property
    def num_up_blocks(self) -> int:
        return len(self.decoder_block_out_channels)

    @property
    def resnets_per_block(self) -> int:
        """``UpDecoderBlock2D`` uses ``layers_per_block + 1`` resnets."""
        return self.layers_per_block + 1

    @property
    def patch_factor(self) -> int:
        return int(self.patch_size[0])

    @property
    def spatial_scale(self) -> int:
        """Latent -> image scale: pixel shuffle x2 then 2x per up block except last."""
        return self.patch_factor * (2 ** (self.num_up_blocks - 1))

    @property
    def latent_input_channels(self) -> int:
        """Channels of the pipeline latent before pixel shuffle (4 * 32 = 128)."""
        return self.latent_channels * self.patch_factor * self.patch_factor

    @property
    def conv_in_channels(self) -> int:
        return self.decoder_block_out_channels[-1]

    @property
    def conv_norm_out_channels(self) -> int:
        return self.decoder_block_out_channels[0]

    @property
    def up_block_channels(self) -> tuple[tuple[int, int], ...]:
        """``(in_channels, out_channels)`` per UpDecoderBlock2D (diffusers order)."""
        rev = tuple(reversed(self.decoder_block_out_channels))
        pairs: list[tuple[int, int]] = []
        prev = rev[0]
        for out_ch in rev:
            pairs.append((prev, out_ch))
            prev = out_ch
        return tuple(pairs)

    @property
    def attention_channels(self) -> int:
        return self.conv_in_channels

    @property
    def attention_head_dim_resolved(self) -> int:
        return (
            self.conv_in_channels
            if self.attention_head_dim is None
            else int(self.attention_head_dim)
        )

    @property
    def attention_heads(self) -> int:
        return self.attention_channels // self.attention_head_dim_resolved

    @property
    def prefix_block(self) -> int:
        """Block whose resnets end the full-image prefix (N-3; 1 for the MOSS VAE)."""
        return self.num_up_blocks - 3

    @property
    def prefix_keep_state(self) -> str:
        return (
            f"decoder.up_blocks.{self.prefix_block}."
            f"resnets.{self.resnets_per_block - 1}.out"
        )

    @classmethod
    def from_config_file(cls, path: str | Path, **overrides: Any) -> VaeConfig:
        """Build a config from a diffusers VAE ``config.json``."""
        data = json.loads(Path(path).read_text())
        dec = data.get("decoder_block_out_channels") or data.get("block_out_channels")
        if dec is None:
            raise ValueError(
                f"{path}: no decoder_block_out_channels / block_out_channels"
            )
        patch = tuple(int(x) for x in data.get("patch_size", (2, 2)))
        kwargs: dict[str, Any] = {
            "decoder_block_out_channels": tuple(int(x) for x in dec),
            "latent_channels": int(data.get("latent_channels", 32)),
            "out_channels": int(data.get("out_channels", 3)),
            "norm_num_groups": int(data.get("norm_num_groups", 32)),
            "batch_norm_eps": float(data.get("batch_norm_eps", 1e-4)),
            "group_norm_eps": float(data.get("group_norm_eps", 1e-6)),
            "patch_size": patch,
            "layers_per_block": int(data.get("layers_per_block", 2)),
        }
        kwargs.update(overrides)
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Functional operations matching the FLUX.2 VAE
# ---------------------------------------------------------------------------


def _conv3x3(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Apply a 3x3 convolution with padding 1."""
    return F.conv2d(x, weight, bias, stride=1, padding=1)


def _conv1x1(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Apply a 1x1 convolution."""
    return F.conv2d(x, weight, bias, stride=1, padding=0)


def _linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Apply a linear projection."""
    return F.linear(x, weight, bias)


def _bn_normalize(
    z: torch.Tensor, running_var: torch.Tensor, running_mean: torch.Tensor, eps: float
) -> torch.Tensor:
    """Pipeline bn formula exactly: ``z * sqrt(running_var + eps) + running_mean``."""
    scale = (running_var + eps).sqrt().to(z).view(1, -1, 1, 1)
    bias = running_mean.to(z).view(1, -1, 1, 1)
    return z * scale + bias


def _pixel_shuffle(z: torch.Tensor, factor: int) -> torch.Tensor:
    """Pipeline pixel shuffle exactly: reshape/permute/reshape."""
    b, c, h, w = z.shape
    f = int(factor)
    return (
        z.reshape(b, c // (f * f), f, f, h, w)
        .permute(0, 1, 4, 2, 5, 3)
        .reshape(b, c // (f * f), f * h, f * w)
    )


def _attn_group_norm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, groups: int, eps: float
) -> torch.Tensor:
    """Attention's GroupNorm on the transposed [B, C, H*W] layout.

    diffusers does: [B,HW,C] -> transpose [B,C,HW] -> group_norm -> transpose.
    Starts from NCHW x and returns tokens [B, HW, C] (a non-contiguous view,
    matching the eager layout fold).
    """
    flat = x.flatten(2)  # [B, C, H*W]
    return F.group_norm(flat, groups, weight, bias, eps).transpose(1, 2)


def _attn_residual(residual: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Restore tokens [B,HW,C] -> NCHW and add the attention residual."""
    b, c, h, w = residual.shape
    restored = tokens.transpose(1, 2).reshape(b, c, h, w)
    return residual + restored


def _efficient_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Run SDPA with the fused memory-efficient kernel."""
    if _sdpa_kernel is not None and _SDPBackend is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with _sdpa_kernel(_SDPBackend.EFFICIENT_ATTENTION):
                return F.scaled_dot_product_attention(
                    q, k, v, dropout_p=0.0, is_causal=False
                )
    if hasattr(torch.backends.cuda, "sdp_kernel"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with torch.backends.cuda.sdp_kernel(
                enable_flash=False, enable_math=False, enable_mem_efficient=True
            ):
                return F.scaled_dot_product_attention(
                    q, k, v, dropout_p=0.0, is_causal=False
                )
    raise RuntimeError("no fused efficient SDPA backend available")


def _exact_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    score_limit_bytes: int | None = None,
    prefer_efficient: bool = True,
) -> torch.Tensor:
    """Scaled-dot-product attention with bounded score memory.

    ``q, k, v`` are ``[B, heads, seq, head_dim]``. For large score matrices, use
    the fused memory-efficient kernel when available, otherwise query-chunked
    SDPA. Mask and dropout are disabled.
    """
    b, heads, n, _ = q.shape
    limit = (
        _ATTN_MATH_SCORE_BYTES if score_limit_bytes is None else int(score_limit_bytes)
    )
    score_bytes = b * heads * n * n * q.element_size()
    if score_bytes <= limit:
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
    if prefer_efficient and q.is_cuda:
        try:
            return _efficient_sdpa(q, k, v)
        except Exception:  # noqa: BLE001, S110 - use chunked attention
            pass
    # Query-chunked attention: each score tile stays under the limit.
    out = torch.empty_like(q)
    per_query = max(1, b * heads * n * q.element_size())
    chunk_budget = limit if limit > 0 else _ATTN_MATH_SCORE_BYTES
    chunk = max(1, min(n, chunk_budget // per_query))
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        out[:, :, start:end, :] = F.scaled_dot_product_attention(
            q[:, :, start:end, :], k, v, dropout_p=0.0, is_causal=False
        )
    return out


def _attn_sdpa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, head_dim: int
) -> torch.Tensor:
    """Run single-head VAE attention with SDPA."""
    b, n, dim = q.shape
    qh = q.reshape(b, n, heads, head_dim).transpose(1, 2)
    kh = k.reshape(b, n, heads, head_dim).transpose(1, 2)
    vh = v.reshape(b, n, heads, head_dim).transpose(1, 2)
    out = _exact_sdpa(qh, kh, vh)
    return out.transpose(1, 2).reshape(b, n, dim)


# ---------------------------------------------------------------------------
# Row helpers and row builders
# ---------------------------------------------------------------------------


def _R(
    row_id: str,
    kind: str,
    ins: Mapping[str, str],
    outs: Mapping[str, str],
    weights: Iterable[str] = (),
    fn: Callable | None = None,
    params: Mapping[str, Any] | None = None,
) -> Row:
    """Create a Row from logical -> state maps (same convention as dit.py)."""
    ins_d = dict(ins)
    outs_d = dict(outs)
    if fn is None:
        raise ValueError(f"VAE row {row_id!r} needs an operation")
    return Row(
        row_id=row_id,
        name=row_id,
        kind=kind,
        weights=tuple(weights),
        inputs=tuple(ins_d.keys()),
        outputs=tuple(outs_d.keys()),
        input_states=tuple(ins_d.values()),
        output_states=tuple(outs_d.values()),
        fn=fn,
        params=dict(params or {}),
    )


def _resnet_rows(
    cfg: VaeConfig,
    prefix: str,
    x_in: str,
    x_out: str,
    in_channels: int,
    out_channels: int,
) -> list[Row]:
    """Rows for one diffusers ``ResnetBlock2D`` (pre-norm, SiLU, dropout 0, scale 1).

    Eager order: norm1, silu1, conv1, norm2, silu2, conv2, [conv_shortcut],
    residual_add.  ``conv_shortcut`` (1x1) exists iff in != out channels and is
    executed after conv2, exactly like ``ResnetBlock2D.forward``.
    """
    groups = cfg.norm_num_groups
    eps = cfg.group_norm_eps
    shortcut = in_channels != out_channels
    rows: list[Row] = []

    def k(name: str) -> str:
        return f"{prefix}.{name}"

    def add(
        row_id: str,
        kind: str,
        ins: Mapping[str, str],
        outs: Mapping[str, str],
        weights: Iterable[str],
        fn: Callable,
    ) -> None:
        rows.append(_R(row_id, kind, ins, outs, weights, fn))

    add(
        f"{prefix}.norm1",
        "W-GN",
        {"x": x_in},
        {"y": k("n1")},
        (k("norm1.weight"), k("norm1.bias")),
        lambda inp, w, c: {
            "y": F.group_norm(
                inp["x"], groups, w[k("norm1.weight")], w[k("norm1.bias")], eps
            )
        },
    )
    add(
        f"{prefix}.silu1",
        "A",
        {"x": k("n1")},
        {"y": k("a1")},
        (),
        lambda inp, w, c: {"y": F.silu(inp["x"])},
    )
    add(
        f"{prefix}.conv1",
        "W-Conv",
        {"x": k("a1")},
        {"y": k("c1")},
        (k("conv1.weight"), k("conv1.bias")),
        lambda inp, w, c: {
            "y": _conv3x3(inp["x"], w[k("conv1.weight")], w[k("conv1.bias")])
        },
    )
    add(
        f"{prefix}.norm2",
        "W-GN",
        {"x": k("c1")},
        {"y": k("n2")},
        (k("norm2.weight"), k("norm2.bias")),
        lambda inp, w, c: {
            "y": F.group_norm(
                inp["x"], groups, w[k("norm2.weight")], w[k("norm2.bias")], eps
            )
        },
    )
    add(
        f"{prefix}.silu2",
        "A",
        {"x": k("n2")},
        {"y": k("a2")},
        (),
        lambda inp, w, c: {"y": F.silu(inp["x"])},
    )
    add(
        f"{prefix}.conv2",
        "W-Conv",
        {"x": k("a2")},
        {"y": k("c2")},
        (k("conv2.weight"), k("conv2.bias")),
        lambda inp, w, c: {
            "y": _conv3x3(inp["x"], w[k("conv2.weight")], w[k("conv2.bias")])
        },
    )
    if shortcut:
        add(
            f"{prefix}.conv_shortcut",
            "W-Conv",
            {"x": x_in},
            {"y": k("sc")},
            (k("conv_shortcut.weight"), k("conv_shortcut.bias")),
            lambda inp, w, c: {
                "y": _conv1x1(
                    inp["x"], w[k("conv_shortcut.weight")], w[k("conv_shortcut.bias")]
                )
            },
        )
        add_ins = {"a": k("sc"), "b": k("c2")}
    else:
        add_ins = {"a": x_in, "b": k("c2")}
    # diffusers: (input_tensor + hidden_states) / output_scale_factor; scale=1
    add(
        f"{prefix}.residual_add",
        "M",
        add_ins,
        {"y": x_out},
        (),
        lambda inp, w, c: {"y": inp["a"] + inp["b"]},
    )
    return rows


def _attention_rows(cfg: VaeConfig, prefix: str, x_in: str, x_out: str) -> list[Row]:
    """Rows for the single mid-block ``Attention`` (heads=1, head_dim=384).

    Folded views: NCHW -> tokens layout fold is inside ``group_norm``; head
    layout is inside ``sdpa``; token -> NCHW restore is inside ``residual_add``.
    ``to_out.1`` Dropout(0) and the /1.0 rescale are exact identities and omitted.
    """
    groups = cfg.norm_num_groups
    eps = cfg.group_norm_eps
    heads = cfg.attention_heads
    head_dim = cfg.attention_head_dim_resolved
    rows: list[Row] = []

    def k(name: str) -> str:
        return f"{prefix}.{name}"

    rows.append(
        _R(
            f"{prefix}.group_norm",
            "W-GN",
            {"x": x_in},
            {"y": k("gn")},
            (k("group_norm.weight"), k("group_norm.bias")),
            lambda inp, w, c: {
                "y": _attn_group_norm(
                    inp["x"],
                    w[k("group_norm.weight")],
                    w[k("group_norm.bias")],
                    groups,
                    eps,
                )
            },
        )
    )
    for name in ("to_q", "to_k", "to_v"):
        rows.append(
            _R(
                f"{prefix}.{name}",
                "W-Linear",
                {"x": k("gn")},
                {"y": k(name)},
                (k(f"{name}.weight"), k(f"{name}.bias")),
                lambda inp, w, c, name=name: {
                    "y": _linear(inp["x"], w[k(f"{name}.weight")], w[k(f"{name}.bias")])
                },
            )
        )
    rows.append(
        _R(
            f"{prefix}.sdpa",
            "R",
            {"q": k("to_q"), "k": k("to_k"), "v": k("to_v")},
            {"y": k("attn")},
            (),
            lambda inp, w, c: {
                "y": _attn_sdpa(inp["q"], inp["k"], inp["v"], heads, head_dim)
            },
        )
    )
    rows.append(
        _R(
            f"{prefix}.to_out.0",
            "W-Linear",
            {"x": k("attn")},
            {"y": k("o")},
            (k("to_out.0.weight"), k("to_out.0.bias")),
            lambda inp, w, c: {
                "y": _linear(inp["x"], w[k("to_out.0.weight")], w[k("to_out.0.bias")])
            },
        )
    )
    rows.append(
        _R(
            f"{prefix}.residual_add",
            "M",
            {"a": x_in, "b": k("o")},
            {"y": x_out},
            (),
            lambda inp, w, c: {"y": _attn_residual(inp["a"], inp["b"])},
        )
    )
    return rows


def build_vae_decode_rows(cfg: VaeConfig | None = None) -> list[Row]:
    """Build the VAE decode table.

    Includes the pipeline ``bn`` and ``pixel_shuffle`` rows and the final
    ``clamp(-1, 1)``. Denormalization and image saving remain with the caller.
    Weighted row ids match checkpoint module paths.
    """
    cfg = cfg or VaeConfig()
    rows: list[Row] = []

    # ---- pipeline pre-decode: bn + pixel shuffle -------------------------
    rows.append(
        _R(
            "bn",
            "W-BN",
            {"x": "latents"},
            {"y": "bn.out"},
            ("bn.running_var", "bn.running_mean"),
            lambda inp, w, c: {
                "y": _bn_normalize(
                    inp["x"],
                    w["bn.running_var"],
                    w["bn.running_mean"],
                    cfg.batch_norm_eps,
                )
            },
        )
    )
    rows.append(
        _R(
            "pixel_shuffle",
            "S",
            {"x": "bn.out"},
            {"y": "pixel_shuffle.out"},
            (),
            lambda inp, w, c: {"y": _pixel_shuffle(inp["x"], cfg.patch_factor)},
        )
    )

    # ---- vae.decode: post_quant_conv + decoder.conv_in -------------------
    rows.append(
        _R(
            "post_quant_conv",
            "W-Conv",
            {"x": "pixel_shuffle.out"},
            {"y": "post_quant_conv.out"},
            ("post_quant_conv.weight", "post_quant_conv.bias"),
            lambda inp, w, c: {
                "y": _conv1x1(
                    inp["x"], w["post_quant_conv.weight"], w["post_quant_conv.bias"]
                )
            },
        )
    )
    rows.append(
        _R(
            "decoder.conv_in",
            "W-Conv",
            {"x": "post_quant_conv.out"},
            {"y": "decoder.conv_in.out"},
            ("decoder.conv_in.weight", "decoder.conv_in.bias"),
            lambda inp, w, c: {
                "y": _conv3x3(
                    inp["x"], w["decoder.conv_in.weight"], w["decoder.conv_in.bias"]
                )
            },
        )
    )

    # ---- decoder.mid_block: resnet0 -> attention -> resnet1 --------------
    mid_ch = cfg.conv_in_channels
    cur = "decoder.conv_in.out"
    rows.extend(
        _resnet_rows(
            cfg,
            "decoder.mid_block.resnets.0",
            cur,
            "decoder.mid_block.resnets.0.out",
            mid_ch,
            mid_ch,
        )
    )
    cur = "decoder.mid_block.resnets.0.out"
    rows.extend(
        _attention_rows(
            cfg,
            "decoder.mid_block.attentions.0",
            cur,
            "decoder.mid_block.attentions.0.out",
        )
    )
    cur = "decoder.mid_block.attentions.0.out"
    rows.extend(
        _resnet_rows(
            cfg,
            "decoder.mid_block.resnets.1",
            cur,
            "decoder.mid_block.resnets.1.out",
            mid_ch,
            mid_ch,
        )
    )
    cur = "decoder.mid_block.resnets.1.out"

    # ---- decoder.up_blocks.0..N-1 ----------------------------------------
    pairs = cfg.up_block_channels
    for b in range(cfg.num_up_blocks):
        in_ch, out_ch = pairs[b]
        for r_i in range(cfg.resnets_per_block):
            rc_in = in_ch if r_i == 0 else out_ch
            prefix = f"decoder.up_blocks.{b}.resnets.{r_i}"
            out_state = f"{prefix}.out"
            rows.extend(_resnet_rows(cfg, prefix, cur, out_state, rc_in, out_ch))
            cur = out_state
        if b != cfg.num_up_blocks - 1:
            interp_state = f"decoder.up_blocks.{b}.upsamplers.0.interp"
            rows.append(
                _R(
                    f"decoder.up_blocks.{b}.upsamplers.0.interpolate",
                    "I",
                    {"x": cur},
                    {"y": interp_state},
                    (),
                    lambda inp, w, c: {
                        "y": F.interpolate(inp["x"], scale_factor=2.0, mode="nearest")
                    },
                )
            )
            conv_id = f"decoder.up_blocks.{b}.upsamplers.0.conv"
            out_state = f"decoder.up_blocks.{b}.out"
            rows.append(
                _R(
                    conv_id,
                    "W-Conv",
                    {"x": interp_state},
                    {"y": out_state},
                    (f"{conv_id}.weight", f"{conv_id}.bias"),
                    lambda inp, w, c, conv_id=conv_id: {
                        "y": _conv3x3(
                            inp["x"], w[f"{conv_id}.weight"], w[f"{conv_id}.bias"]
                        )
                    },
                )
            )
            cur = out_state

    # ---- decoder tail: conv_norm_out -> SiLU -> conv_out -> clamp --------
    rows.append(
        _R(
            "decoder.conv_norm_out",
            "W-GN",
            {"x": cur},
            {"y": "decoder.conv_norm_out.out"},
            ("decoder.conv_norm_out.weight", "decoder.conv_norm_out.bias"),
            lambda inp, w, c: {
                "y": F.group_norm(
                    inp["x"],
                    cfg.norm_num_groups,
                    w["decoder.conv_norm_out.weight"],
                    w["decoder.conv_norm_out.bias"],
                    cfg.group_norm_eps,
                )
            },
        )
    )
    rows.append(
        _R(
            "decoder.conv_act",
            "A",
            {"x": "decoder.conv_norm_out.out"},
            {"y": "decoder.conv_act.out"},
            (),
            lambda inp, w, c: {"y": F.silu(inp["x"])},
        )
    )
    rows.append(
        _R(
            "decoder.conv_out",
            "W-Conv",
            {"x": "decoder.conv_act.out"},
            {"y": "decoder.conv_out.out"},
            ("decoder.conv_out.weight", "decoder.conv_out.bias"),
            lambda inp, w, c: {
                "y": _conv3x3(
                    inp["x"], w["decoder.conv_out.weight"], w["decoder.conv_out.bias"]
                )
            },
        )
    )
    rows.append(
        _R(
            "clamp",
            "C",
            {"x": "decoder.conv_out.out"},
            {"y": "images"},
            (),
            lambda inp, w, c: {"y": inp["x"].clamp(cfg.clamp_min, cfg.clamp_max)},
        )
    )
    return rows


def build_vae_decode_graph(cfg: VaeConfig | None = None) -> Graph:
    """Full 121-row decode graph; keep state is ``images``."""
    return build_graph(build_vae_decode_rows(cfg), keep={"images"})


_MID_KEEP_STATE = "decoder.mid_block.resnets.1.out"


def _split_at_state(rows: Sequence[Row], keep_state: str) -> int:
    """Return the row index after the producer of a state."""
    for index, row in enumerate(rows):
        if keep_state in row.out_states():
            return index + 1
    raise ValueError(f"state {keep_state!r} is not produced by any row")


def vae_mid_keep_state() -> str:
    """State kept by the GraphRunner prefix used in tiled mode (mid block out, H/8)."""
    return _MID_KEEP_STATE


def vae_mid_prefix_row_count(cfg: VaeConfig | None = None) -> int:
    """Return the row count through the mid block."""
    cfg = cfg or VaeConfig()
    return _split_at_state(build_vae_decode_rows(cfg), _MID_KEEP_STATE)


def vae_prefix_keep_state(cfg: VaeConfig | None = None) -> str:
    """Return the kept state of the full-image prefix."""
    return (cfg or VaeConfig()).prefix_keep_state


def vae_prefix_row_count(cfg: VaeConfig | None = None) -> int:
    """Return the row count through the full-image prefix."""
    cfg = cfg or VaeConfig()
    return _split_at_state(build_vae_decode_rows(cfg), cfg.prefix_keep_state)


def build_vae_mid_prefix_graph(cfg: VaeConfig | None = None) -> Graph:
    """GraphRunner prefix used in tiled mode: rows through the mid block (H/8).

    Its keep state is ``decoder.mid_block.resnets.1.out``.  This is the part of
    the table where GraphRunner's host state tier is cheap (states
    are H/8 x H/8, <= 96 MiB at 2048) and includes the mid attention rows.
    """
    cfg = cfg or VaeConfig()
    rows = build_vae_decode_rows(cfg)
    count = _split_at_state(rows, _MID_KEEP_STATE)
    return build_graph(rows[:count], keep={_MID_KEEP_STATE})


def build_vae_prefix_graph(cfg: VaeConfig | None = None) -> Graph:
    """Full-image prefix graph (rows through ``up_blocks[N-3].resnets[-1]``, H/4).

    Used for inspection / unit tests.  In tiled mode this prefix is executed as
    ``build_vae_mid_prefix_graph`` (GraphRunner) followed by
    ``vae_gpu_segment_rows`` (GPU-resident Row executor).
    """
    cfg = cfg or VaeConfig()
    rows = build_vae_decode_rows(cfg)
    count = _split_at_state(rows, cfg.prefix_keep_state)
    return build_graph(rows[:count], keep={cfg.prefix_keep_state})


def vae_gpu_segment_rows(cfg: VaeConfig | None = None) -> list[Row]:
    """Rows between the mid block and the tiling boundary (up_blocks 0..N-3, H/4).

    In tiled mode these full-image rows are executed on the GPU by
    ``_run_gpu_rows`` (same ``Row`` objects / weight keys), avoiding ~5 s of
    PCIe host staging at 2048 while staying below ~2 GiB.
    """
    cfg = cfg or VaeConfig()
    rows = build_vae_decode_rows(cfg)
    mid = _split_at_state(rows, _MID_KEEP_STATE)
    prefix = _split_at_state(rows, cfg.prefix_keep_state)
    return rows[mid:prefix]


def vae_tiled_region_rows(cfg: VaeConfig | None = None) -> list[Row]:
    """Rows from ``up_blocks[N-3]``'s upsample through ``clamp`` (tiled driver)."""
    cfg = cfg or VaeConfig()
    rows = build_vae_decode_rows(cfg)
    count = _split_at_state(rows, cfg.prefix_keep_state)
    return rows[count:]


def vae_weighted_row_keys(cfg: VaeConfig | None = None) -> dict[str, tuple[str, ...]]:
    """``{row_id: (weight keys...)}`` for the weighted rows, in execution order."""
    rows = build_vae_decode_rows(cfg)
    return {row.row_id: row.weights for row in rows if row.weights}


def expected_weight_keys(cfg: VaeConfig | None = None) -> set[str]:
    """All checkpoint keys the decode graph owns."""
    cfg = cfg or VaeConfig()
    return {key for row in build_vae_decode_rows(cfg) for key in row.weights}


def describe_vae_rows(cfg: VaeConfig | None = None) -> dict[str, Any]:
    """Inspectable summary of the decode table (row counts, keys, kinds, split)."""
    cfg = cfg or VaeConfig()
    rows = build_vae_decode_rows(cfg)
    weighted = [r for r in rows if r.weights]
    zero = [r for r in rows if not r.weights]
    all_keys = [key for r in rows for key in r.weights]
    unique_keys = set(all_keys)
    mid_count = _split_at_state(rows, _MID_KEEP_STATE)
    prefix_count = _split_at_state(rows, cfg.prefix_keep_state)
    kinds: dict[str, int] = {}
    for row in rows:
        kinds[row.kind] = kinds.get(row.kind, 0) + 1
    return {
        "row_count": len(rows),
        "weighted_rows": len(weighted),
        "zero_weight_rows": len(zero),
        "owned_key_count": len(unique_keys),
        "duplicate_keys": sorted(k for k in unique_keys if all_keys.count(k) > 1),
        "kind_counts": kinds,
        "row_ids": [r.row_id for r in rows],
        "weighted_row_ids": [r.row_id for r in weighted],
        "zero_weight_row_ids": [r.row_id for r in zero],
        "weighted_row_keys": {r.row_id: list(r.weights) for r in weighted},
        "mid_prefix_row_count": mid_count,
        "mid_keep_state": _MID_KEEP_STATE,
        "mid_prefix_row_ids": [r.row_id for r in rows[:mid_count]],
        "gpu_segment_row_count": prefix_count - mid_count,
        "gpu_segment_row_ids": [r.row_id for r in rows[mid_count:prefix_count]],
        "prefix_row_count": prefix_count,
        "prefix_keep_state": cfg.prefix_keep_state,
        "prefix_row_ids": [r.row_id for r in rows[:prefix_count]],
        "tiled_row_count": len(rows) - prefix_count,
        "tiled_row_ids": [r.row_id for r in rows[prefix_count:]],
        "owned_keys": sorted(unique_keys),
    }


def _call_row_hook(
    hook: Callable[[str, list[str]], None] | None, phase: str, row_ids: Sequence[str]
) -> None:
    """Call an optional row hook."""
    if hook is not None:
        hook(phase, list(row_ids))


def _run_gpu_rows(
    rows: Sequence[Row],
    initial_states: Mapping[str, torch.Tensor],
    weight_store: WeightStore,
    *,
    device: torch.device,
    keep: Iterable[str],
    lane: Lane | None = None,
    row_hook: Callable[[str, list[str]], None] | None = None,
) -> dict[str, torch.Tensor]:
    """Execute a contiguous ``Row`` segment on the GPU without host staging.

    Used in tiled mode for the full-image rows between the mid block (H/8) and
    the tiling boundary (H/4).  Those rows all fit comfortably in VRAM, whereas
    GraphRunner's per-row CPU state tier would move hundreds of MiB per row over
    PCIe (~5 s at 2048).  Row objects, weight keys, execution order and
    dead-state release match the full table.
    """
    keep_set = set(keep)
    row_list = list(rows)
    last_use: dict[str, int] = {}
    for index, row in enumerate(row_list):
        for name in row.in_states():
            last_use[name] = max(last_use.get(name, index), index)
        for name in row.out_states():
            last_use.setdefault(name, index)
    for name in initial_states:
        last_use.setdefault(name, -1)
    states: dict[str, torch.Tensor] = dict(initial_states)
    lane = lane or Lane("image0")
    with torch.inference_mode():
        for index, row in enumerate(row_list):
            _call_row_hook(row_hook, "start", [row.row_id])
            weights = (
                weight_store.load_many(row.weights, device=device)
                if row.weights
                else {}
            )
            inputs = {
                logical: states[actual]
                for logical, actual in zip(row.inputs, row.in_states())
            }
            ctx = RowContext(
                row=row,
                lane=lane,
                row_index=index,
                run_id="vae-gpu-rows",
                stage="execute",
            )
            out = row.fn(inputs, weights, ctx)
            if not isinstance(out, dict):
                raise TypeError(
                    f"row {row.row_id} ({row.name}) must return dict, got {type(out)!r}"
                )
            missing = [name for name in row.outputs if name not in out]
            if missing:
                raise KeyError(
                    f"row {row.row_id} ({row.name}) missing outputs {missing}"
                )
            extra = [name for name in out if name not in row.outputs]
            if extra:
                raise KeyError(
                    f"row {row.row_id} ({row.name}) returned undeclared outputs {extra}"
                )
            for logical, actual in zip(row.outputs, row.out_states()):
                states[actual] = out[logical]
            del weights, inputs, out
            # Release states after their last use.
            for name in set(row.in_states()):
                if name not in keep_set and last_use.get(name, -1) <= index:
                    states.pop(name, None)
            for name in set(row.out_states()):
                if name not in keep_set and last_use.get(name, index) <= index:
                    states.pop(name, None)
            _call_row_hook(row_hook, "done", [row.row_id])
    missing_keep = [name for name in keep_set if name not in states]
    if missing_keep:
        raise KeyError(f"GPU row segment did not produce keep states {missing_keep}")
    return {name: states[name] for name in keep_set}


# ---------------------------------------------------------------------------
# Tiled execution: crop / halo geometry and per-tile ops
# ---------------------------------------------------------------------------

Crop = tuple[int, int, int, int]  # (y0, x0, y1, x1), half-open in full-image pixels
FullHW = tuple[int, int]


def _expand(crop: Crop, radius: int, full_hw: FullHW) -> Crop:
    """Expand a crop by ``radius`` pixels, clamped to the full image."""
    full_h, full_w = full_hw
    return (
        max(0, crop[0] - radius),
        max(0, crop[1] - radius),
        min(full_h, crop[2] + radius),
        min(full_w, crop[3] + radius),
    )


def _tile_crops(height: int, width: int, tile: int) -> Iterable[Crop]:
    """Yield spatial crops covering an image."""
    for y0 in range(0, height, tile):
        y1 = min(height, y0 + tile)
        for x0 in range(0, width, tile):
            x1 = min(width, x0 + tile)
            yield (y0, x0, y1, x1)


def _tile_count(height: int, width: int, tile: int) -> int:
    """Return the number of tiles."""
    return ((height + tile - 1) // tile) * ((width + tile - 1) // tile)


def _full_provider(
    full: torch.Tensor, device: torch.device | None = None
) -> Callable[[Crop], torch.Tensor]:
    """Provider that slices a materialized full-image tensor for a crop.

    If ``device`` is given and differs from the tensor's device (e.g. the full
    image is offloaded to CPU for 4K decodes), the crop is moved to ``device``.
    """
    if device is None or full.device == device:
        return lambda crop: full[:, :, crop[0] : crop[2], crop[1] : crop[3]]

    def provider(crop: Crop) -> torch.Tensor:
        tile = full[:, :, crop[0] : crop[2], crop[1] : crop[3]]
        if tile.device != device:
            tile = tile.to(device, non_blocking=False).contiguous()
        return tile

    return provider


def _upsample_conv_low_crop(out_crop: Crop, high_hw: FullHW) -> Crop:
    """Low-res input crop needed to compute ``conv3x3(nearest2x(x))`` for ``out_crop``."""
    high_h, high_w = high_hw
    y0, x0, y1, x1 = out_crop
    a0 = max(y0 - 1, 0)
    a1 = min(y1 + 1, high_h)
    b0 = max(x0 - 1, 0)
    b1 = min(x1 + 1, high_w)
    l0, l1 = a0 // 2, (a1 - 1) // 2 + 1
    c0, c1 = b0 // 2, (b1 - 1) // 2 + 1
    return (l0, c0, l1, c1)


def _upsample_conv_tile(
    x_low_tile: torch.Tensor,
    low_crop: Crop,
    out_crop: Crop,
    high_hw: FullHW,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Crop ``conv3x3(nearest2x(x_low))`` with edge-only padding."""
    high_h, high_w = high_hw
    y0, x0, y1, x1 = out_crop
    a0 = max(y0 - 1, 0)
    a1 = min(y1 + 1, high_h)
    b0 = max(x0 - 1, 0)
    b1 = min(x1 + 1, high_w)
    expected_low = (
        low_crop[2] - low_crop[0] == (a1 - 1) // 2 + 1 - a0 // 2
        and low_crop[3] - low_crop[1] == (b1 - 1) // 2 + 1 - b0 // 2
    )
    if not expected_low:
        raise ValueError(
            f"low crop {low_crop} does not match upsampler need for {out_crop}"
        )
    up = F.interpolate(x_low_tile, scale_factor=2.0, mode="nearest")
    ry0 = a0 - 2 * low_crop[0]
    ry1 = a1 - 2 * low_crop[0]
    rx0 = b0 - 2 * low_crop[1]
    rx1 = b1 - 2 * low_crop[1]
    region = up[:, :, ry0:ry1, rx0:rx1]
    pad_h = (y1 - y0) + 2
    pad_w = (x1 - x0) + 2
    padded = region.new_zeros((region.shape[0], region.shape[1], pad_h, pad_w))
    top = a0 - (y0 - 1)
    left = b0 - (x0 - 1)
    padded[:, :, top : top + (a1 - a0), left : left + (b1 - b0)] = region
    return F.conv2d(padded, weight, bias, stride=1, padding=0)


def _upsample_conv_from_full(
    x_low_full: torch.Tensor,
    out_crop: Crop,
    high_hw: FullHW,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Crop of the upsampler conv from a materialized low-res full tensor."""
    low_crop = _upsample_conv_low_crop(out_crop, high_hw)
    low_tile = x_low_full[:, :, low_crop[0] : low_crop[2], low_crop[1] : low_crop[3]]
    return _upsample_conv_tile(low_tile, low_crop, out_crop, high_hw, weight, bias)


def _make_upsample_provider(
    x_low_full: torch.Tensor,
    high_hw: FullHW,
    weight: torch.Tensor,
    bias: torch.Tensor,
    device: torch.device | None = None,
) -> Callable[[Crop], torch.Tensor]:
    """Lazy provider computing high-res upsample-conv crops from a full low-res tensor.

    ``device`` allows ``x_low_full`` to live on CPU (4K offload): each low-res
    crop is moved to the compute device before the upsample conv.
    """
    if device is None or x_low_full.device == device:
        return lambda crop: _upsample_conv_from_full(
            x_low_full, crop, high_hw, weight, bias
        )

    def provider(crop: Crop) -> torch.Tensor:
        low_crop = _upsample_conv_low_crop(crop, high_hw)
        low_tile = x_low_full[
            :, :, low_crop[0] : low_crop[2], low_crop[1] : low_crop[3]
        ]
        if low_tile.device != device:
            low_tile = low_tile.to(device, non_blocking=False).contiguous()
        return _upsample_conv_tile(low_tile, low_crop, crop, high_hw, weight, bias)

    return provider


def _tiled_upsample_conv_full(
    x_low_full: torch.Tensor,
    *,
    high_hw: FullHW,
    weight: torch.Tensor,
    bias: torch.Tensor,
    tile: int,
    device: torch.device,
    out_device: torch.device | None = None,
) -> torch.Tensor:
    """Materialize the upsampler output by spatial tiling.

    ``out_device`` may be CPU for large decodes.
    """
    high_h, high_w = high_hw
    target = device if out_device is None else out_device
    out = torch.empty(
        (x_low_full.shape[0], weight.shape[0], high_h, high_w),
        device=target,
        dtype=x_low_full.dtype,
    )
    for out_crop in _tile_crops(high_h, high_w, tile):
        tile_out = _upsample_conv_from_full(x_low_full, out_crop, high_hw, weight, bias)
        if target != device:
            tile_out = tile_out.to(target, non_blocking=False)
        out[:, :, out_crop[0] : out_crop[2], out_crop[1] : out_crop[3]] = tile_out
    return out


def _conv3x3_tile(
    x_tile: torch.Tensor,
    x_crop: Crop,
    out_crop: Crop,
    full_hw: FullHW,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Crop a padded 3x3 convolution with edge-only zero padding."""
    full_h, full_w = full_hw
    y0, x0, y1, x1 = out_crop
    if x_crop != _expand(out_crop, 1, full_hw):
        raise ValueError(
            f"conv3x3 input crop {x_crop} != expand({out_crop}, 1, {full_hw})"
        )
    pad_h = (y1 - y0) + 2
    pad_w = (x1 - x0) + 2
    padded = x_tile.new_zeros((x_tile.shape[0], x_tile.shape[1], pad_h, pad_w))
    oy0, oy1 = max(y0 - 1, 0), min(y1 + 1, full_h)
    ox0, ox1 = max(x0 - 1, 0), min(x1 + 1, full_w)
    sy0, sy1 = oy0 - x_crop[0], oy1 - x_crop[0]
    sx0, sx1 = ox0 - x_crop[1], ox1 - x_crop[1]
    ty0, ty1 = oy0 - (y0 - 1), oy1 - (y0 - 1)
    tx0, tx1 = ox0 - (x0 - 1), ox1 - (x0 - 1)
    padded[:, :, ty0:ty1, tx0:tx1] = x_tile[:, :, sy0:sy1, sx0:sx1]
    return F.conv2d(padded, weight, bias, stride=1, padding=0)


def _conv1x1_tile(
    x_tile: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Apply a 1x1 convolution to a tile."""
    return F.conv2d(x_tile, weight, bias, stride=1, padding=0)


def _gn_accumulate(
    tile: torch.Tensor, sums: torch.Tensor, sumsqs: torch.Tensor, groups: int
) -> None:
    """Accumulate per-group sum / sum-of-squares of a tile in float64."""
    b, c, h, w = tile.shape
    xg = tile.reshape(b, groups, c // groups, h * w).to(torch.float64)
    sums += xg.sum(dim=(2, 3))
    sumsqs += xg.square().sum(dim=(2, 3))


def _stats_over_provider(
    provider: Callable[[Crop], torch.Tensor],
    full_hw: FullHW,
    groups: int,
    tile: int,
    eps: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute full-image per-group mean/rstd by streaming tiles."""
    full_h, full_w = full_hw
    sums: torch.Tensor | None = None
    sumsqs: torch.Tensor | None = None
    count = 0
    for crop in _tile_crops(full_h, full_w, tile):
        tile_t = provider(crop)
        if sums is None:
            channels = tile_t.shape[1]
            count = (channels // groups) * full_h * full_w
            sums = torch.zeros(
                (tile_t.shape[0], groups), dtype=torch.float64, device=device
            )
            sumsqs = torch.zeros_like(sums)
        if sums is None or sumsqs is None:
            raise RuntimeError("GroupNorm statistics accumulator was not initialized")
        _gn_accumulate(tile_t, sums, sumsqs, groups)
        del tile_t
    assert sums is not None and sumsqs is not None
    mean64 = sums / float(count)
    var64 = (sumsqs / float(count) - mean64 * mean64).clamp_min_(0.0)
    rstd64 = torch.rsqrt(var64 + float(eps))
    return mean64.float(), rstd64.float()


def _gn_apply_tile(
    x_tile: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    groups: int,
) -> torch.Tensor:
    """Apply GroupNorm to a tile using precomputed full-image per-group stats."""
    b, c, h, w = x_tile.shape
    cg = c // groups
    xg = x_tile.reshape(b, groups, cg, h, w)
    m = mean.to(x_tile.dtype).reshape(1, groups, 1, 1, 1)
    r = rstd.to(x_tile.dtype).reshape(1, groups, 1, 1, 1)
    wv = weight.reshape(1, groups, cg, 1, 1)
    bv = bias.reshape(1, groups, cg, 1, 1)
    y = (xg - m) * r  # Affine output; finish in-place.
    y.mul_(wv)
    y.add_(bv)
    return y.reshape(b, c, h, w)


def _resnet_full(
    *,
    weight_prefix: str,
    in_channels: int,
    out_channels: int,
    groups: int,
    eps: float,
    full_hw: FullHW,
    tile: int,
    input_provider: Callable[[Crop], torch.Tensor],
    weights: Mapping[str, torch.Tensor],
    shortcut: bool,
    device: torch.device,
    extra_halo: int = 0,
    out_device: torch.device | None = None,
) -> torch.Tensor:
    """Compute one full-image ResnetBlock2D from global GroupNorm stats and tiles.

    Each output tile uses a halo of two pixels per 3x3 convolution. ``extra_halo``
    widens the crop without changing the result.
    """
    full_h, full_w = full_hw
    k1w = f"{weight_prefix}.norm1.weight"
    k1b = f"{weight_prefix}.norm1.bias"
    k2w = f"{weight_prefix}.norm2.weight"
    k2b = f"{weight_prefix}.norm2.bias"
    c1w = f"{weight_prefix}.conv1.weight"
    c1b = f"{weight_prefix}.conv1.bias"
    c2w = f"{weight_prefix}.conv2.weight"
    c2b = f"{weight_prefix}.conv2.bias"
    scw = f"{weight_prefix}.conv_shortcut.weight"
    scb = f"{weight_prefix}.conv_shortcut.bias"
    dtype = weights[c1w].dtype

    # 1) full-image GroupNorm stats over the resnet input (norm1)
    mean1, rstd1 = _stats_over_provider(
        input_provider, full_hw, groups, tile, eps, device
    )

    # 2) full-image GroupNorm stats over conv1(silu(norm1(x))) (norm2)
    def conv1_out_provider(crop: Crop) -> torch.Tensor:
        in_crop = _expand(crop, 1, full_hw)
        in_tile = input_provider(in_crop)
        a1 = F.silu(
            _gn_apply_tile(in_tile, mean1, rstd1, weights[k1w], weights[k1b], groups)
        )
        del in_tile
        return _conv3x3_tile(a1, in_crop, crop, full_hw, weights[c1w], weights[c1b])

    mean2, rstd2 = _stats_over_provider(
        conv1_out_provider, full_hw, groups, tile, eps, device
    )
    del conv1_out_provider

    # 3) output pass: recompute each output tile from the full-image input
    target = device if out_device is None else out_device
    out = torch.empty((1, out_channels, full_h, full_w), device=target, dtype=dtype)
    e = int(extra_halo)
    for out_crop in _tile_crops(full_h, full_w, tile):
        in_crop = _expand(out_crop, 2 + e, full_hw)
        in_tile = input_provider(in_crop)
        a1 = F.silu(
            _gn_apply_tile(in_tile, mean1, rstd1, weights[k1w], weights[k1b], groups)
        )
        c1_crop = _expand(out_crop, 1 + e, full_hw)
        c1 = _conv3x3_tile(a1, in_crop, c1_crop, full_hw, weights[c1w], weights[c1b])
        del a1
        a2 = F.silu(
            _gn_apply_tile(c1, mean2, rstd2, weights[k2w], weights[k2b], groups)
        )
        del c1
        c2_crop = _expand(out_crop, e, full_hw)
        c2 = _conv3x3_tile(a2, c1_crop, c2_crop, full_hw, weights[c2w], weights[c2b])
        del a2
        if c2_crop != out_crop:
            c2 = c2[
                :,
                :,
                out_crop[0] - c2_crop[0] : out_crop[2] - c2_crop[0],
                out_crop[1] - c2_crop[1] : out_crop[3] - c2_crop[1],
            ]
        # residual base at crop O (sub-slice of the larger in_tile)
        if in_crop == out_crop:
            base = in_tile
        else:
            base = in_tile[
                :,
                :,
                out_crop[0] - in_crop[0] : out_crop[2] - in_crop[0],
                out_crop[1] - in_crop[1] : out_crop[3] - in_crop[1],
            ]
        if shortcut:
            sc = _conv1x1_tile(base, weights[scw], weights[scb])
        else:
            sc = base
        tile_out = sc + c2
        if target != device:
            tile_out = tile_out.to(target, non_blocking=False)
        out[:, :, out_crop[0] : out_crop[2], out_crop[1] : out_crop[3]] = tile_out
        del in_tile, base, sc, c2, tile_out
    return out


def _sync(device: torch.device) -> None:
    """Synchronize CUDA when available."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _maybe_empty_cache(device: torch.device) -> None:
    """Empty the CUDA cache when available."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _tiled_decode_highres(
    state_holder: list[torch.Tensor],
    height: int,
    width: int,
    cfg: VaeConfig,
    weights: Mapping[str, torch.Tensor],
    *,
    tile: int,
    halo: int,
    device: torch.device,
    row_hook: Callable[[str, list[str]], None] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Execute the tiled high-resolution region from the ``up_blocks[N-3]`` upsample.

    ``row_hook`` receives ``("start"|"done", [row_id, ...])`` around each fused
    stage, in decode-table order. ``state_holder`` holds the H/4 prefix output
    ``up_blocks[N-3].resnets[-1].out``; the function consumes it.
    """
    started = time.perf_counter()
    num_blocks = cfg.num_up_blocks
    resnets = cfg.resnets_per_block
    groups = cfg.norm_num_groups
    eps = cfg.group_norm_eps
    pairs = cfg.up_block_channels
    b_up = num_blocks - 3  # upsample of this block: H/4 -> H/2
    b_mid = num_blocks - 2  # resnets at H/2 + upsample to H
    b_high = num_blocks - 1  # resnets at H, no upsample
    h2, w2 = height // 2, width // 2
    h4, w4 = height // 4, width // 4

    phases: dict[str, float] = {}
    meta: dict[str, Any] = {
        "phases": phases,
        "tiles": {},
        "gn_stats_passes": 4 * resnets + 1,
        "fusions": [
            "up_blocks[N-3].upsamplers.0.interpolate+conv fused per tile",
            "up_blocks[N-2].upsamplers.0.interpolate+conv computed per tile",
            "GroupNorm full-image mean/rstd + pointwise affine apply per tile",
        ],
        "exact_receptive_halo": {"per_resnet": 2, "upsample_conv": 1},
        "extra_halo": int(halo),
        "tile": int(tile),
    }

    # Large canvases keep full-image intermediates in host RAM and stream tiles
    # to the GPU. Smaller canvases keep intermediates on the GPU.
    offload = int(height) * int(width) > 4_500_000
    full_dev = torch.device("cpu") if offload else device
    meta["offload_full_to_cpu"] = bool(offload)
    meta["full_storage"] = "cpu" if offload else "cuda"

    u1 = state_holder.pop()
    if tuple(u1.shape[-2:]) != (h4, w4):
        raise ValueError(
            f"prefix state resolution {tuple(u1.shape[-2:])} != expected {(h4, w4)}"
        )

    # ---- 1) up_blocks[b_up] upsampler: u1 (H/4) -> x0 (H/2), materialized ---
    t0 = time.perf_counter()
    up_low_id = f"decoder.up_blocks.{b_up}.upsamplers.0.conv"
    up_low_rows = [
        f"decoder.up_blocks.{b_up}.upsamplers.0.interpolate",
        up_low_id,
    ]
    _call_row_hook(row_hook, "start", up_low_rows)
    x0 = _tiled_upsample_conv_full(
        u1,
        high_hw=(h2, w2),
        weight=weights[f"{up_low_id}.weight"],
        bias=weights[f"{up_low_id}.bias"],
        tile=tile,
        device=device,
        out_device=full_dev,
    )
    del u1
    _call_row_hook(row_hook, "done", up_low_rows)
    _sync(device)
    phases["tiled_upsample_low"] = time.perf_counter() - t0
    meta["tiles"]["upsample_low"] = _tile_count(h2, w2, tile)
    _maybe_empty_cache(device)

    # ---- 2) up_blocks[b_mid] resnets at H/2 (materialize each output) ------
    t0 = time.perf_counter()
    in_ch, out_ch = pairs[b_mid]
    cur: torch.Tensor | None = x0
    x0 = None
    for r_i in range(resnets):
        prefix = f"decoder.up_blocks.{b_mid}.resnets.{r_i}"
        rc_in = in_ch if r_i == 0 else out_ch
        resnet_rows = [
            f"{prefix}.{name}"
            for name in ("norm1", "silu1", "conv1", "norm2", "silu2", "conv2")
        ]
        if rc_in != out_ch:
            resnet_rows.append(f"{prefix}.conv_shortcut")
        resnet_rows.append(f"{prefix}.residual_add")
        if cur is None:
            raise RuntimeError(f"missing input state before {prefix}")
        _call_row_hook(row_hook, "start", resnet_rows)
        out_t = _resnet_full(
            weight_prefix=prefix,
            in_channels=rc_in,
            out_channels=out_ch,
            groups=groups,
            eps=eps,
            full_hw=(h2, w2),
            tile=tile,
            input_provider=_full_provider(cur, device),
            weights=weights,
            shortcut=(rc_in != out_ch),
            device=device,
            extra_halo=halo,
            out_device=full_dev,
        )
        _call_row_hook(row_hook, "done", resnet_rows)
        cur = out_t
        _maybe_empty_cache(device)
    if cur is None:
        raise RuntimeError("up_blocks mid segment produced no output")
    x2 = cur  # [1, out_ch, H/2, W/2]
    cur = None  # drop the extra alias so x2 can be released after high-res r0
    _sync(device)
    phases["up_blocks_mid"] = time.perf_counter() - t0
    meta["tiles"]["up_blocks_mid"] = _tile_count(h2, w2, tile)

    # ---- 3) up_blocks[b_high] resnets at H; input y is lazy upsample(x2) ---
    t0 = time.perf_counter()
    up_mid_id = f"decoder.up_blocks.{b_mid}.upsamplers.0.conv"
    if x2 is None:
        raise RuntimeError("up_blocks high segment has no H/2 input")
    y_provider = _make_upsample_provider(
        x2,
        (height, width),
        weights[f"{up_mid_id}.weight"],
        weights[f"{up_mid_id}.bias"],
        device=device,
    )
    in_ch, out_ch = pairs[b_high]
    prev: torch.Tensor | None = None
    up_mid_rows = [
        f"decoder.up_blocks.{b_mid}.upsamplers.0.interpolate",
        f"decoder.up_blocks.{b_mid}.upsamplers.0.conv",
    ]
    for r_i in range(resnets):
        prefix = f"decoder.up_blocks.{b_high}.resnets.{r_i}"
        rc_in = in_ch if r_i == 0 else out_ch
        if r_i == 0:
            provider = y_provider
        else:
            if prev is None:
                raise RuntimeError(f"missing previous resnet output before {prefix}")
            provider = _full_provider(prev, device)
        resnet_rows = [
            f"{prefix}.{name}"
            for name in ("norm1", "silu1", "conv1", "norm2", "silu2", "conv2")
        ]
        if rc_in != out_ch:
            resnet_rows.append(f"{prefix}.conv_shortcut")
        resnet_rows.append(f"{prefix}.residual_add")
        stage_rows = (up_mid_rows + resnet_rows) if r_i == 0 else resnet_rows
        if provider is None:
            raise RuntimeError(f"missing input provider before {prefix}")
        _call_row_hook(row_hook, "start", stage_rows)
        out_t = _resnet_full(
            weight_prefix=prefix,
            in_channels=rc_in,
            out_channels=out_ch,
            groups=groups,
            eps=eps,
            full_hw=(height, width),
            tile=tile,
            input_provider=provider,
            weights=weights,
            shortcut=(rc_in != out_ch),
            device=device,
            extra_halo=halo,
            out_device=full_dev,
        )
        _call_row_hook(row_hook, "done", stage_rows)
        provider = None
        if r_i == 0:
            y_provider = None  # drop lazy-provider refs to x2
            x2 = None
        prev = out_t
        _maybe_empty_cache(device)
    if prev is None:
        raise RuntimeError("up_blocks high segment produced no output")
    z2 = prev
    prev = None
    _sync(device)
    phases["up_blocks_high"] = time.perf_counter() - t0
    meta["tiles"]["up_blocks_high"] = _tile_count(height, width, tile)

    # ---- 4) tail: conv_norm_out GN + SiLU + conv_out, tiled; then clamp ----
    t0 = time.perf_counter()
    tail_rows = [
        "decoder.conv_norm_out",
        "decoder.conv_act",
        "decoder.conv_out",
        "clamp",
    ]
    _call_row_hook(row_hook, "start", tail_rows)
    if z2 is None:
        raise RuntimeError("tail segment has no H input")
    mean_t, rstd_t = _stats_over_provider(
        _full_provider(z2, device), (height, width), groups, tile, eps, device
    )
    gnw = weights["decoder.conv_norm_out.weight"]
    gnb = weights["decoder.conv_norm_out.bias"]
    cw = weights["decoder.conv_out.weight"]
    cb = weights["decoder.conv_out.bias"]
    out = torch.empty(
        (1, cfg.out_channels, height, width), device=device, dtype=torch.float32
    )
    for out_crop in _tile_crops(height, width, tile):
        z_crop = _expand(out_crop, 1, (height, width))
        z_tile = z2[:, :, z_crop[0] : z_crop[2], z_crop[1] : z_crop[3]]
        if z_tile.device != device:
            z_tile = z_tile.to(device, non_blocking=False).contiguous()
        a = F.silu(_gn_apply_tile(z_tile, mean_t, rstd_t, gnw, gnb, groups))
        out[:, :, out_crop[0] : out_crop[2], out_crop[1] : out_crop[3]] = _conv3x3_tile(
            a, z_crop, out_crop, (height, width), cw, cb
        )
    del z2
    out.clamp_(cfg.clamp_min, cfg.clamp_max)
    _sync(device)
    _call_row_hook(row_hook, "done", tail_rows)
    phases["tail"] = time.perf_counter() - t0
    meta["tiles"]["tail"] = _tile_count(height, width, tile)
    phases["tiled_total"] = time.perf_counter() - started
    meta["modes"] = {
        "up_blocks_mid_upsample": "per-tile upsample+conv",
        "prefix_output": "u1 (H/4) materialized through up_blocks[N-3].resnets[-1]",
    }
    return out, meta


# ---------------------------------------------------------------------------
# Public decode API
# ---------------------------------------------------------------------------


def _validate_inputs(
    latents: torch.Tensor,
    cfg: VaeConfig,
) -> tuple[int, int, int, int]:
    """Validate latent shape and compute image dimensions."""
    if not torch.is_tensor(latents):
        raise TypeError(f"latents must be a torch.Tensor, got {type(latents)!r}")
    if latents.ndim != 4:
        raise ValueError(f"latents must be [1,C,h,w], got shape {tuple(latents.shape)}")
    if latents.shape[0] != 1:
        raise ValueError(f"decode_vae supports batch size 1, got B={latents.shape[0]}")
    if latents.shape[1] != cfg.latent_input_channels:
        raise ValueError(
            f"latents channels {latents.shape[1]} != {cfg.latent_input_channels} "
            f"(latent_channels={cfg.latent_channels}, patch_size={cfg.patch_size})"
        )
    latent_h, latent_w = int(latents.shape[2]), int(latents.shape[3])
    if latent_h < 1 or latent_w < 1:
        raise ValueError(f"invalid latent spatial shape {tuple(latents.shape)}")
    height, width = latent_h * cfg.spatial_scale, latent_w * cfg.spatial_scale
    return latent_h, latent_w, height, width


def decode_vae(
    latents: torch.Tensor,
    weight_store: WeightStore,
    *,
    cfg: VaeConfig | None = None,
    tile: int | None = None,
    halo: int | None = None,
    tiled: bool | None = None,
    collect_stats: bool = True,
    return_dict: bool | None = None,
    device: str | torch.device = "cuda",
    reset_peak: bool = False,
) -> torch.Tensor | dict[str, Any]:
    """Decode FLUX.2 latents with the VAE row graph.

    Parameters
    ----------
    latents:
        Latent tensor ``[1, 128, h, w]`` in fp32 (``h = H/16``).
    weight_store:
        ``gridpipe.graph.WeightStore`` for the VAE checkpoint.
    cfg:
        :class:`VaeConfig`; uses the MOSS-Image configuration by default.
    tile:
        Output tile edge in pixels for the tiled path.
    halo:
        Extra pixels added to each tiled ResNet crop.
    tiled:
        ``None`` selects tiled mode when ``max(H, W) >= cfg.tiled_min_size``;
        ``True`` forces tiling; ``False`` runs the full graph.
    collect_stats:
        Return image plus diagnostics when true.
    device:
        Compute device (default ``"cuda"``).
    reset_peak:
        Reset CUDA peak-memory counters before the decode.
    """
    cfg = cfg or VaeConfig()
    device = torch.device(device)
    latents = latents.to(device=device, dtype=torch.float32)
    latent_h, latent_w, height, width = _validate_inputs(latents, cfg)
    if tiled is None:
        tiled = max(height, width) >= cfg.tiled_min_size
    tile = int(cfg.default_tile if tile is None else tile)
    halo = int(cfg.default_halo if halo is None else halo)
    if tile < 8:
        raise ValueError(f"tile must be >= 8, got {tile}")
    if halo < 0:
        raise ValueError(f"halo must be >= 0, got {halo}")
    if return_dict is None:
        return_dict = bool(collect_stats)

    if reset_peak and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    rows = build_vae_decode_rows(cfg)
    graph = build_graph(rows, keep={"images"})
    mid_count = _split_at_state(rows, _MID_KEEP_STATE)
    prefix_count = _split_at_state(rows, cfg.prefix_keep_state)
    lane = Lane(
        "image0",
        {
            "latent_h": latent_h,
            "latent_w": latent_w,
            "height": height,
            "width": width,
            "tile": tile,
            "halo": halo,
            "tiled": bool(tiled),
        },
    )
    initial = {"image0": {"latents": latents}}
    started = time.perf_counter()

    run_stats = None
    runner_seconds: float | None = None
    gpu_segment_seconds: float | None = None
    prefix_seconds: float | None = None
    tiled_weight_seconds: float | None = None
    tiled_seconds: float | None = None
    tiled_meta: dict[str, Any] | None = None

    with torch.inference_mode():
        if not tiled:
            runner = GraphRunner(weight_store, device=device)
            t0 = time.perf_counter()
            outputs, _host, run_stats = runner.run(
                graph, [lane], initial, run_id="vae-full"
            )
            runner_seconds = time.perf_counter() - t0
            image = outputs["image0"]["images"].to(device)
            del outputs, _host
            mode = "full"
        else:
            # Segment 0 (GraphRunner host tier): rows through the mid block.
            mid_graph = build_graph(rows[:mid_count], keep={_MID_KEEP_STATE})
            runner = GraphRunner(weight_store, device=device)
            t0 = time.perf_counter()
            outputs, _host, run_stats = runner.run(
                mid_graph, [lane], initial, run_id="vae-mid"
            )
            runner_seconds = time.perf_counter() - t0
            if _MID_KEEP_STATE not in outputs.get("image0", {}):
                raise RuntimeError(
                    f"mid prefix graph did not return state {_MID_KEEP_STATE!r}"
                )
            mid_state = outputs["image0"][_MID_KEEP_STATE].to(device)
            del outputs, _host
            _maybe_empty_cache(device)

            # Segment 1 (GPU-resident Row executor): up_blocks 0..N-3, H/4.
            t0 = time.perf_counter()
            gpu_segment = _run_gpu_rows(
                rows[mid_count:prefix_count],
                {_MID_KEEP_STATE: mid_state},
                weight_store,
                device=device,
                keep={cfg.prefix_keep_state},
                lane=lane,
            )
            gpu_segment_seconds = time.perf_counter() - t0
            u1_holder = [gpu_segment[cfg.prefix_keep_state]]
            del gpu_segment, mid_state
            _maybe_empty_cache(device)
            prefix_seconds = runner_seconds + gpu_segment_seconds

            # Segment 2 (tiling driver): up_blocks[N-3] upsample through clamp.
            tiled_rows = rows[prefix_count:]
            tiled_keys: list[str] = []
            seen: set[str] = set()
            for row in tiled_rows:
                for key in row.weights:
                    if key not in seen:
                        seen.add(key)
                        tiled_keys.append(key)
            prefix_keys = {k for row in rows[:prefix_count] for k in row.weights}
            overlap = prefix_keys.intersection(seen)
            if overlap:
                raise RuntimeError(
                    f"keys owned by both prefix and tiled rows: {sorted(overlap)}"
                )
            t0 = time.perf_counter()
            tiled_weights = weight_store.load_many(tiled_keys, device=device)
            tiled_weight_seconds = time.perf_counter() - t0
            t0 = time.perf_counter()
            image, tiled_meta = _tiled_decode_highres(
                u1_holder,
                height,
                width,
                cfg,
                tiled_weights,
                tile=tile,
                halo=halo,
                device=device,
            )
            tiled_seconds = time.perf_counter() - t0
            del tiled_weights
            _maybe_empty_cache(device)
            mode = "tiled"
            tiled_meta["execution"] = {
                "runner_rows": mid_count,
                "gpu_row_rows": prefix_count - mid_count,
                "tiled_rows": len(rows) - prefix_count,
                "runner_keep_state": _MID_KEEP_STATE,
                "gpu_row_keep_state": cfg.prefix_keep_state,
            }

    total_seconds = time.perf_counter() - started
    if not torch.isfinite(image).all():
        raise FloatingPointError("VAE decode produced non-finite values")
    if tuple(image.shape) != (1, cfg.out_channels, height, width):
        raise RuntimeError(
            f"decode produced shape {tuple(image.shape)}, expected {(1, cfg.out_channels, height, width)}"
        )
    if image.dtype != torch.float32:
        raise RuntimeError(f"decode produced dtype {image.dtype}, expected float32")

    peak_alloc = peak_reserved = None
    if device.type == "cuda" and torch.cuda.is_available():
        peak_alloc = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
    stats = {
        "mode": mode,
        "height": height,
        "width": width,
        "latent_h": latent_h,
        "latent_w": latent_w,
        "rows_total": len(rows),
        "rows_weighted": sum(1 for r in rows if r.weights),
        "rows_zero_weight": sum(1 for r in rows if not r.weights),
        "owned_weight_keys": len({k for r in rows for k in r.weights}),
        "rows_mid_prefix": mid_count if tiled else 0,
        "rows_gpu_segment": (prefix_count - mid_count) if tiled else 0,
        "rows_prefix": prefix_count if tiled else 0,
        "rows_tiled_region": (len(rows) - prefix_count) if tiled else 0,
        "mid_keep_state": _MID_KEEP_STATE if tiled else None,
        "prefix_keep_state": cfg.prefix_keep_state if tiled else None,
        "tile": tile if tiled else None,
        "halo": halo if tiled else None,
        "seconds": round(total_seconds, 4),
        "runner_seconds": None if runner_seconds is None else round(runner_seconds, 4),
        "gpu_segment_seconds": None
        if gpu_segment_seconds is None
        else round(gpu_segment_seconds, 4),
        "prefix_seconds": None if prefix_seconds is None else round(prefix_seconds, 4),
        "tiled_weight_seconds": None
        if tiled_weight_seconds is None
        else round(tiled_weight_seconds, 4),
        "tiled_seconds": None if tiled_seconds is None else round(tiled_seconds, 4),
        "graph_runner": None if run_stats is None else run_stats.as_dict(),
        "tiled": tiled_meta,
        "peak_gpu_allocated_bytes": peak_alloc,
        "peak_gpu_reserved_bytes": peak_reserved,
        "peak_gpu_allocated_gib": None
        if peak_alloc is None
        else round(peak_alloc / 2**30, 3),
        "peak_gpu_reserved_gib": None
        if peak_reserved is None
        else round(peak_reserved / 2**30, 3),
        "output_shape": list(image.shape),
        "output_dtype": str(image.dtype),
        "output_min": float(image.min().item()),
        "output_max": float(image.max().item()),
        "clamped": True,
    }
    if return_dict:
        return {
            "image": image,
            "stats": stats,
            "mode": mode,
            "rows": len(rows),
            "tile": tile if tiled else None,
            "halo": halo if tiled else None,
        }
    return image


def decode_vae_image(
    latents: torch.Tensor,
    weight_store: WeightStore,
    **kwargs: Any,
) -> torch.Tensor:
    """Convenience wrapper returning only the clamped fp32 image tensor."""
    kwargs["collect_stats"] = False
    result = decode_vae(latents, weight_store, **kwargs)
    if not isinstance(result, torch.Tensor):
        raise TypeError("decode_vae with collect_stats=False must return a Tensor")
    return result
