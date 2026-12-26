"""DiT row graph for MOSSImageTransformer.

Rows follow the MOSS-Image checkpoint keys and are built for a concrete image
size and skip set. Per-lane values come from lane metadata. ``build_dit_rows``
returns the complete graph.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn import functional as F

from .graph import Graph, Row, build_graph
from .kernels import fused_rotate, fused_situ


@dataclass(frozen=True)
class DitConfig:
    dim: int = 3072
    ffn_dim: int = 8192
    num_heads: int = 24
    num_layers: int = 42
    text_dim: int = 4096
    freq_dim: int = 256
    latent_channels: int = 128
    rope_base: float = 10000.0
    height: int = 2048
    width: int = 2048
    eps: float = 1e-6

    @property
    def head_dim(self) -> int:
        return self.dim // self.num_heads

    @property
    def latent_h(self) -> int:
        return self.height // 16

    @property
    def latent_w(self) -> int:
        return self.width // 16

    @property
    def video_tokens(self) -> int:
        return self.latent_h * self.latent_w


# ---------------------------------------------------------------------------
# functional operations matching the MOSS-Image DiT checkpoint
# ---------------------------------------------------------------------------


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm with PyTorch's fused kernel."""
    return F.rms_norm(x, (x.shape[-1],), weight, eps)


def _situ(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """SiTU activation with a fused Triton path."""
    return fused_situ(hidden, gate)


def _rotate(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Half-split RoPE rotation with a fused Triton path."""
    return fused_rotate(x, rope)


def _rope_rotate_qk(
    q: torch.Tensor, k: torch.Tensor, rope: torch.Tensor, heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply half-split RoPE to q and k and move heads to dim 1."""
    b, n, _ = q.shape
    shape = (b, n, heads, q.shape[-1] // heads)
    qr = _rotate(q.reshape(shape), rope).transpose(1, 2)
    kr = _rotate(k.reshape(shape), rope).transpose(1, 2)
    return qr, kr


def _sdpa(qr: torch.Tensor, kr: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Run unmasked SDPA and restore the [B, N, D] layout."""
    b, n, dim = v.shape
    heads = qr.shape[1]
    vr = v.reshape(b, n, heads, dim // heads).transpose(1, 2)
    out = F.scaled_dot_product_attention(qr, kr, vr, dropout_p=0.0, is_causal=False)
    return out.transpose(1, 2).reshape(b, n, dim)


def _linear(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None
) -> torch.Tensor:
    """Apply a linear projection."""
    return F.linear(x, w, b)


def _rms_head(
    x: torch.Tensor, weight: torch.Tensor, heads: int, eps: float = 1e-6
) -> torch.Tensor:
    """Apply RMSNorm per attention head and restore [B, N, D]."""
    b, n, dim = x.shape
    return _rmsnorm(x.reshape(b, n, heads, dim // heads), weight, eps).reshape(
        b, n, dim
    )


# ---------------------------------------------------------------------------
# row helper
# ---------------------------------------------------------------------------


def _R(
    row_id: str,
    kind: str,
    *,
    ins: dict[str, str] | None = None,
    outs: dict[str, str] | None = None,
    weights: tuple[str, ...] = (),
    fn: Callable,
    params: dict[str, Any] | None = None,
) -> Row:
    """Create a Row from {logical_name: state_name} maps."""
    ins = ins or {}
    outs = outs or {}
    return Row(
        row_id=row_id,
        name=row_id,
        kind=kind,
        weights=tuple(weights),
        inputs=tuple(ins.keys()),
        outputs=tuple(outs.keys()),
        input_states=tuple(ins.values()),
        output_states=tuple(outs.values()),
        fn=fn,
        params=params or {},
    )


# ---------------------------------------------------------------------------
# row builders
# ---------------------------------------------------------------------------


def _text_block_rows(
    cfg: DitConfig, prefix: str, x_in: str, x_out: str, rope_in: str, wp: str
) -> list[Row]:
    """Build rows for one DiT text block."""
    p = prefix
    r: list[Row] = []
    r.append(
        _R(
            f"{p}.norm1",
            "W-Norm",
            weights=(f"{wp}.norm1.weight",),
            ins={"x": x_in},
            outs={"n1": f"{p}.n1"},
            fn=lambda inp, w, c: {
                "n1": _rmsnorm(inp["x"], w[f"{wp}.norm1.weight"], cfg.eps)
            },
        )
    )
    r.append(
        _R(
            f"{p}.qkv",
            "W-Linear",
            weights=(f"{wp}.qkv.weight", f"{wp}.qkv.bias"),
            ins={"n1": f"{p}.n1"},
            outs={"qkv": f"{p}.qkv"},
            fn=lambda inp, w, c: {
                "qkv": _linear(inp["n1"], w[f"{wp}.qkv.weight"], w[f"{wp}.qkv.bias"])
            },
        )
    )
    r.append(
        _R(
            f"{p}.qkv_split",
            "S",
            ins={"qkv": f"{p}.qkv"},
            outs={"q": f"{p}.q", "k": f"{p}.k", "v": f"{p}.v"},
            fn=lambda inp, w, c: dict(zip(("q", "k", "v"), inp["qkv"].chunk(3, -1))),
        )
    )
    r.append(
        _R(
            f"{p}.q_norm",
            "W-Norm",
            weights=(f"{wp}.q_norm.weight",),
            ins={"q": f"{p}.q"},
            outs={"qn": f"{p}.qn"},
            fn=lambda inp, w, c: {
                "qn": _rms_head(
                    inp["q"], w[f"{wp}.q_norm.weight"], cfg.num_heads, cfg.eps
                )
            },
        )
    )
    r.append(
        _R(
            f"{p}.k_norm",
            "W-Norm",
            weights=(f"{wp}.k_norm.weight",),
            ins={"k": f"{p}.k"},
            outs={"kn": f"{p}.kn"},
            fn=lambda inp, w, c: {
                "kn": _rms_head(
                    inp["k"], w[f"{wp}.k_norm.weight"], cfg.num_heads, cfg.eps
                )
            },
        )
    )
    r.append(
        _R(
            f"{p}.rope_rotate_qk",
            "S/M",
            ins={"qn": f"{p}.qn", "kn": f"{p}.kn", "rope": rope_in},
            outs={"qr": f"{p}.qr", "kr": f"{p}.kr"},
            fn=lambda inp, w, c: dict(
                zip(
                    ("qr", "kr"),
                    _rope_rotate_qk(inp["qn"], inp["kn"], inp["rope"], cfg.num_heads),
                )
            ),
        )
    )
    r.append(
        _R(
            f"{p}.sdpa",
            "R",
            ins={"qr": f"{p}.qr", "kr": f"{p}.kr", "v": f"{p}.v"},
            outs={"attn": f"{p}.attn"},
            fn=lambda inp, w, c: {"attn": _sdpa(inp["qr"], inp["kr"], inp["v"])},
        )
    )
    r.append(
        _R(
            f"{p}.proj",
            "W-Linear",
            weights=(f"{wp}.proj.weight", f"{wp}.proj.bias"),
            ins={"attn": f"{p}.attn"},
            outs={"proj": f"{p}.proj"},
            fn=lambda inp, w, c: {
                "proj": _linear(
                    inp["attn"], w[f"{wp}.proj.weight"], w[f"{wp}.proj.bias"]
                )
            },
        )
    )
    r.append(
        _R(
            f"{p}.residual_add_attn",
            "M",
            ins={"x": x_in, "proj": f"{p}.proj"},
            outs={"x1": f"{p}.x1"},
            fn=lambda inp, w, c: {"x1": inp["x"] + inp["proj"]},
        )
    )
    r.append(
        _R(
            f"{p}.norm2",
            "W-Norm",
            weights=(f"{wp}.norm2.weight",),
            ins={"x1": f"{p}.x1"},
            outs={"n2": f"{p}.n2"},
            fn=lambda inp, w, c: {
                "n2": _rmsnorm(inp["x1"], w[f"{wp}.norm2.weight"], cfg.eps)
            },
        )
    )
    r.append(
        _R(
            f"{p}.ffn_up",
            "W-Linear",
            weights=(f"{wp}.ffn_up.weight", f"{wp}.ffn_up.bias"),
            ins={"n2": f"{p}.n2"},
            outs={"up": f"{p}.up"},
            fn=lambda inp, w, c: {
                "up": _linear(
                    inp["n2"], w[f"{wp}.ffn_up.weight"], w[f"{wp}.ffn_up.bias"]
                )
            },
        )
    )
    r.append(
        _R(
            f"{p}.ffn_gate",
            "W-Linear",
            weights=(f"{wp}.ffn_gate.weight", f"{wp}.ffn_gate.bias"),
            ins={"n2": f"{p}.n2"},
            outs={"gate": f"{p}.gate"},
            fn=lambda inp, w, c: {
                "gate": _linear(
                    inp["n2"], w[f"{wp}.ffn_gate.weight"], w[f"{wp}.ffn_gate.bias"]
                )
            },
        )
    )
    r.append(
        _R(
            f"{p}.situ",
            "M",
            ins={"up": f"{p}.up", "gate": f"{p}.gate"},
            outs={"situ": f"{p}.situ"},
            fn=lambda inp, w, c: {"situ": _situ(inp["up"], inp["gate"])},
        )
    )
    r.append(
        _R(
            f"{p}.ffn_down",
            "W-Linear",
            weights=(f"{wp}.ffn_down.weight", f"{wp}.ffn_down.bias"),
            ins={"situ": f"{p}.situ"},
            outs={"down": f"{p}.down"},
            fn=lambda inp, w, c: {
                "down": _linear(
                    inp["situ"], w[f"{wp}.ffn_down.weight"], w[f"{wp}.ffn_down.bias"]
                )
            },
        )
    )
    r.append(
        _R(
            f"{p}.residual_add_ffn",
            "M",
            ins={"x1": f"{p}.x1", "down": f"{p}.down"},
            outs={"x_out": x_out},
            fn=lambda inp, w, c: {"x_out": inp["x1"] + inp["down"]},
        )
    )
    return r


def _main_block_rows(
    cfg: DitConfig, layer: int, x_in: str, x_out: str, rope_in: str, mod_in: str
) -> list[Row]:
    """Build rows for one DiT main block."""
    p = f"L{layer}"
    wp = f"layers.{layer}"
    r: list[Row] = []
    r.append(
        _R(
            f"{p}.mod_unbind",
            "S",
            ins={"mod": mod_in},
            outs={
                n: f"{p}.{n}"
                for n in (
                    "shift_a",
                    "scale_a",
                    "gate_a",
                    "shift_f",
                    "scale_f",
                    "gate_f",
                )
            },
            fn=lambda inp, w, c: dict(
                zip(
                    ("shift_a", "scale_a", "gate_a", "shift_f", "scale_f", "gate_f"),
                    inp["mod"].unbind(1),
                )
            ),
        )
    )
    r.append(
        _R(
            f"{p}.norm1",
            "W-Norm",
            weights=(f"{wp}.norm1.weight",),
            ins={"x": x_in},
            outs={"n1": f"{p}.n1"},
            fn=lambda inp, w, c: {
                "n1": _rmsnorm(inp["x"], w[f"{wp}.norm1.weight"], cfg.eps)
            },
        )
    )
    r.append(
        _R(
            f"{p}.mod_affine_attn",
            "M",
            ins={"n1": f"{p}.n1", "scale_a": f"{p}.scale_a", "shift_a": f"{p}.shift_a"},
            outs={"y": f"{p}.y"},
            fn=lambda inp, w, c: {
                "y": torch.addcmul(
                    inp["shift_a"][:, None], inp["n1"], (1 + inp["scale_a"])[:, None]
                ).to(inp["n1"].dtype)
            },
        )
    )
    r.append(
        _R(
            f"{p}.proj.q",
            "W-Linear",
            weights=(f"{wp}.proj.q.weight",),
            ins={"y": f"{p}.y"},
            outs={"q": f"{p}.q"},
            fn=lambda inp, w, c: {"q": _linear(inp["y"], w[f"{wp}.proj.q.weight"])},
        )
    )
    r.append(
        _R(
            f"{p}.q_norm",
            "W-Norm",
            weights=(f"{wp}.q_norm.weight",),
            ins={"q": f"{p}.q"},
            outs={"qn": f"{p}.qn"},
            fn=lambda inp, w, c: {
                "qn": _rms_head(
                    inp["q"], w[f"{wp}.q_norm.weight"], cfg.num_heads, cfg.eps
                )
            },
        )
    )
    r.append(
        _R(
            f"{p}.proj.k",
            "W-Linear",
            weights=(f"{wp}.proj.k.weight",),
            ins={"y": f"{p}.y"},
            outs={"k": f"{p}.k"},
            fn=lambda inp, w, c: {"k": _linear(inp["y"], w[f"{wp}.proj.k.weight"])},
        )
    )
    r.append(
        _R(
            f"{p}.k_norm",
            "W-Norm",
            weights=(f"{wp}.k_norm.weight",),
            ins={"k": f"{p}.k"},
            outs={"kn": f"{p}.kn"},
            fn=lambda inp, w, c: {
                "kn": _rms_head(
                    inp["k"], w[f"{wp}.k_norm.weight"], cfg.num_heads, cfg.eps
                )
            },
        )
    )
    r.append(
        _R(
            f"{p}.proj.v",
            "W-Linear",
            weights=(f"{wp}.proj.v.weight",),
            ins={"y": f"{p}.y"},
            outs={"v": f"{p}.v"},
            fn=lambda inp, w, c: {"v": _linear(inp["y"], w[f"{wp}.proj.v.weight"])},
        )
    )
    r.append(
        _R(
            f"{p}.rope_rotate_qk",
            "S/M",
            ins={"qn": f"{p}.qn", "kn": f"{p}.kn", "rope": rope_in},
            outs={"qr": f"{p}.qr", "kr": f"{p}.kr"},
            fn=lambda inp, w, c: dict(
                zip(
                    ("qr", "kr"),
                    _rope_rotate_qk(inp["qn"], inp["kn"], inp["rope"], cfg.num_heads),
                )
            ),
        )
    )
    r.append(
        _R(
            f"{p}.sdpa",
            "R",
            ins={"qr": f"{p}.qr", "kr": f"{p}.kr", "v": f"{p}.v"},
            outs={"attn": f"{p}.attn"},
            fn=lambda inp, w, c: {"attn": _sdpa(inp["qr"], inp["kr"], inp["v"])},
        )
    )
    r.append(
        _R(
            f"{p}.proj.o",
            "W-Linear",
            weights=(f"{wp}.proj.o.weight",),
            ins={"attn": f"{p}.attn"},
            outs={"o": f"{p}.o"},
            fn=lambda inp, w, c: {"o": _linear(inp["attn"], w[f"{wp}.proj.o.weight"])},
        )
    )
    r.append(
        _R(
            f"{p}.attn_residual",
            "M",
            ins={"x": x_in, "o": f"{p}.o", "gate_a": f"{p}.gate_a"},
            outs={"x1": f"{p}.x1"},
            fn=lambda inp, w, c: {
                "x1": torch.addcmul(inp["x"], inp["o"], inp["gate_a"][:, None])
            },
        )
    )
    r.append(
        _R(
            f"{p}.norm2",
            "W-Norm",
            weights=(f"{wp}.norm2.weight",),
            ins={"x1": f"{p}.x1"},
            outs={"n2": f"{p}.n2"},
            fn=lambda inp, w, c: {
                "n2": _rmsnorm(inp["x1"], w[f"{wp}.norm2.weight"], cfg.eps)
            },
        )
    )
    r.append(
        _R(
            f"{p}.mod_affine_ffn",
            "M",
            ins={"n2": f"{p}.n2", "scale_f": f"{p}.scale_f", "shift_f": f"{p}.shift_f"},
            outs={"y2": f"{p}.y2"},
            fn=lambda inp, w, c: {
                "y2": torch.addcmul(
                    inp["shift_f"][:, None], inp["n2"], (1 + inp["scale_f"])[:, None]
                ).to(inp["n2"].dtype)
            },
        )
    )
    r.append(
        _R(
            f"{p}.ffn_up_gate",
            "W-Linear",
            weights=(f"{wp}.proj.ffn_up_gate.weight",),
            ins={"y2": f"{p}.y2"},
            outs={"ug": f"{p}.ug"},
            fn=lambda inp, w, c: {
                "ug": _linear(inp["y2"], w[f"{wp}.proj.ffn_up_gate.weight"])
            },
        )
    )
    r.append(
        _R(
            f"{p}.ffn_split",
            "S",
            ins={"ug": f"{p}.ug"},
            outs={"hidden": f"{p}.hidden", "gate": f"{p}.gate"},
            fn=lambda inp, w, c: dict(zip(("hidden", "gate"), inp["ug"].chunk(2, -1))),
        )
    )
    r.append(
        _R(
            f"{p}.situ",
            "M",
            ins={"hidden": f"{p}.hidden", "gate": f"{p}.gate"},
            outs={"situ": f"{p}.situ"},
            fn=lambda inp, w, c: {"situ": _situ(inp["hidden"], inp["gate"])},
        )
    )
    r.append(
        _R(
            f"{p}.ffn_down",
            "W-Linear",
            weights=(f"{wp}.proj.ffn_down.weight",),
            ins={"situ": f"{p}.situ"},
            outs={"down": f"{p}.down"},
            fn=lambda inp, w, c: {
                "down": _linear(inp["situ"], w[f"{wp}.proj.ffn_down.weight"])
            },
        )
    )
    r.append(
        _R(
            f"{p}.ffn_residual",
            "M",
            ins={"x1": f"{p}.x1", "down": f"{p}.down", "gate_f": f"{p}.gate_f"},
            outs={"x_out": x_out},
            fn=lambda inp, w, c: {
                "x_out": torch.addcmul(inp["x1"], inp["down"], inp["gate_f"][:, None])
            },
        )
    )
    return r


def build_dit_rows(cfg: DitConfig, skip_layers: tuple[int, ...] = ()) -> Graph:
    """Build the DiT row graph for an image size and skip set."""
    skip = set(skip_layers)
    rows: list[Row] = []

    # ---- time embedding / modulations -----------------------------------
    rows.append(
        _R(
            "time_sinusoid",
            "G",
            ins={"timestep": "timestep"},
            outs={"time_sin": "time_sin"},
            fn=lambda inp, w, c: _time_sinusoid(inp["timestep"], cfg.freq_dim),
        )
    )
    rows.append(
        _R(
            "time_embedding.0",
            "W-Linear",
            weights=("time_embedding.0.weight", "time_embedding.0.bias"),
            ins={"time_sin": "time_sin"},
            outs={"time0": "time0"},
            fn=lambda inp, w, c: {
                "time0": _linear(
                    inp["time_sin"].to(w["time_embedding.0.weight"].dtype),
                    w["time_embedding.0.weight"],
                    w["time_embedding.0.bias"],
                )
            },
        )
    )
    rows.append(
        _R(
            "time_silu",
            "U",
            ins={"time0": "time0"},
            outs={"time1": "time1"},
            fn=lambda inp, w, c: {"time1": F.silu(inp["time0"])},
        )
    )
    rows.append(
        _R(
            "time_embedding.2",
            "W-Linear",
            weights=("time_embedding.2.weight", "time_embedding.2.bias"),
            ins={"time1": "time1"},
            outs={"time": "time"},
            fn=lambda inp, w, c: {
                "time": _linear(
                    inp["time1"],
                    w["time_embedding.2.weight"],
                    w["time_embedding.2.bias"],
                )
            },
        )
    )
    rows.append(
        _R(
            "shared_block_modulation",
            "W-Linear",
            weights=("shared_block_modulation.weight", "shared_block_modulation.bias"),
            ins={"time": "time"},
            outs={"mod": "mod"},
            fn=lambda inp, w, c: {
                "mod": _linear(
                    inp["time"].to(w["shared_block_modulation.weight"].dtype),
                    w["shared_block_modulation.weight"],
                    w["shared_block_modulation.bias"],
                ).view(inp["time"].shape[0], 6, -1)
            },
        )
    )
    rows.append(
        _R(
            "video_head_modulation",
            "W-Linear",
            weights=("video_head_modulation.weight", "video_head_modulation.bias"),
            ins={"time": "time"},
            outs={"head": "head"},
            fn=lambda inp, w, c: {
                "head": _linear(
                    inp["time"].to(w["video_head_modulation.weight"].dtype),
                    w["video_head_modulation.weight"],
                    w["video_head_modulation.bias"],
                ).view(inp["time"].shape[0], 2, -1)
            },
        )
    )

    # ---- per-lane projections -------------------------------------------
    rows.append(
        _R(
            "video_embedder",
            "W-Linear",
            weights=("video_embedder.weight", "video_embedder.bias"),
            ins={"latents": "latents"},
            outs={"video_emb": "video_emb"},
            fn=lambda inp, w, c: {
                "video_emb": _video_embed(
                    inp["latents"], w["video_embedder.weight"], w["video_embedder.bias"]
                )
            },
        )
    )
    rows.append(
        _R(
            "rope_table",
            "W-AUX",
            weights=("rope.bands",),
            outs={"rope": "rope"},
            fn=lambda inp, w, c: {"rope": _rope_table(c, w["rope.bands"], cfg)},
        )
    )
    rows.append(
        _R(
            "rope_text_slice",
            "I",
            ins={"rope": "rope"},
            outs={"rope_text": "rope_text"},
            fn=lambda inp, w, c: {
                "rope_text": inp["rope"][:, -int(c.lane.meta["text_length"]) :, :]
            },
        )
    )
    rows.append(
        _R(
            "text_embedder.proj",
            "W-Linear",
            weights=("text_embedder.proj.weight", "text_embedder.proj.bias"),
            ins={"context": "context"},
            outs={"text_emb": "text_emb"},
            fn=lambda inp, w, c: {
                "text_emb": _text_proj(
                    inp["context"],
                    w["text_embedder.proj.weight"],
                    w["text_embedder.proj.bias"],
                )
            },
        )
    )
    rows.extend(
        _text_block_rows(
            cfg,
            "text_embedder.blocks.0",
            "text_emb",
            "text_block0",
            "rope_text",
            "text_embedder.blocks.0",
        )
    )
    rows.extend(
        _text_block_rows(
            cfg,
            "text_embedder.blocks.1",
            "text_block0",
            "text_block1",
            "rope_text",
            "text_embedder.blocks.1",
        )
    )
    rows.append(
        _R(
            "seq_concat",
            "C",
            ins={"video_emb": "video_emb", "text_block1": "text_block1"},
            outs={"x0": "x0"},
            fn=lambda inp, w, c: {
                "x0": torch.cat((inp["video_emb"], inp["text_block1"]), dim=1)
            },
        )
    )

    # ---- main blocks -----------------------------------------------------
    cur = "x0"
    for layer in range(cfg.num_layers):
        if layer in skip:
            continue
        out = f"L{layer}.out"
        rows.extend(_main_block_rows(cfg, layer, cur, out, "rope", "mod"))
        cur = out

    # ---- final -----------------------------------------------------------
    rows.append(
        _R(
            "final_norm_video",
            "W-Norm",
            weights=("final_norm_video.weight",),
            ins={"x": cur},
            outs={"final_norm": "final_norm"},
            fn=lambda inp, w, c: {
                "final_norm": _final_norm(inp["x"], w["final_norm_video.weight"], cfg)
            },
        )
    )
    rows.append(
        _R(
            "head_modulation_affine",
            "M",
            ins={"final_norm": "final_norm", "head": "head"},
            outs={"head_affine": "head_affine"},
            fn=lambda inp, w, c: {
                "head_affine": inp["final_norm"] * (1 + inp["head"][:, 1, None])
                + inp["head"][:, 0, None]
            },
        )
    )
    rows.append(
        _R(
            "final_linear_video",
            "W-Linear",
            weights=("final_linear_video.weight",),
            ins={"head_affine": "head_affine"},
            outs={"final_linear": "final_linear"},
            fn=lambda inp, w, c: {
                "final_linear": _linear(
                    inp["head_affine"].to(w["final_linear_video.weight"].dtype),
                    w["final_linear_video.weight"],
                )
            },
        )
    )
    rows.append(
        _R(
            "final_layout",
            "I",
            ins={"final_linear": "final_linear"},
            outs={"pred": "pred"},
            fn=lambda inp, w, c: {"pred": _final_layout(inp["final_linear"], c, cfg)},
        )
    )

    return build_graph(rows, keep={"pred"})


# ---------------------------------------------------------------------------
# helpers that need lane metadata
# ---------------------------------------------------------------------------


def _time_sinusoid(
    timestep: torch.Tensor, freq_dim: int = 256
) -> dict[str, torch.Tensor]:
    """Build sinusoidal time features."""
    t = torch.as_tensor(timestep, dtype=torch.float32).reshape(-1)
    if t.numel() != 1:
        raise ValueError("time_sinusoid expects a scalar timestep per lane")
    half = int(freq_dim) // 2
    freq = 10000 ** (-torch.arange(half, device=t.device, dtype=torch.float64) / half)
    phase = t.double()[:, None] * freq
    return {"time_sin": torch.cat((phase.cos(), phase.sin()), -1).float()}


def _video_embed(
    latents: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Project latent video patches into DiT tokens."""
    if latents.ndim != 4:
        raise ValueError(f"latents must be [1,C,h,w], got {tuple(latents.shape)}")
    video = latents.flatten(2).transpose(1, 2)
    return _linear(video.to(weight.dtype).contiguous(), weight, bias)


def _rope_table(ctx: Any, bands: torch.Tensor, cfg: DitConfig) -> torch.Tensor:
    """Build the RoPE table for image and text positions."""
    lane = ctx.lane
    height = int(lane.meta.get("latent_h", cfg.latent_h))
    width = int(lane.meta.get("latent_w", cfg.latent_w))
    text_length = int(lane.meta["text_length"])
    device = bands.device
    h, w = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    image = (
        torch.stack((torch.zeros_like(h), torch.full_like(h, text_length), h, w), -1)
        .flatten(0, 1)
        .float()
    )
    image[:, 2] -= (height - 1) / 2
    image[:, 3] -= (width - 1) / 2
    text = torch.zeros(text_length, 4, device=device, dtype=torch.float32)
    text[:, 1] = torch.arange(text_length, device=device)
    phase = torch.cat((image, text), 0).unsqueeze(-1) * bands.float()
    rope = torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)
    return rope.to(dtype=torch.bfloat16)


def _text_proj(
    context: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Project text features into the DiT width."""
    if context.ndim == 2:
        context = context.unsqueeze(0)
    return _linear(context.to(weight.dtype), weight, bias)


def _final_norm(x: torch.Tensor, weight: torch.Tensor, cfg: DitConfig) -> torch.Tensor:
    """Apply final RMSNorm to video tokens."""
    video = x[:, : cfg.video_tokens]
    return _rmsnorm(video.to(weight.dtype), weight, cfg.eps)


def _final_layout(final_linear: torch.Tensor, ctx: Any, cfg: DitConfig) -> torch.Tensor:
    """Reshape the final linear output into an image tensor."""
    lane = ctx.lane
    h = int(lane.meta.get("latent_h", cfg.latent_h))
    w = int(lane.meta.get("latent_w", cfg.latent_w))
    b, n, c = final_linear.shape
    if n != h * w:
        raise ValueError(f"final_linear token count {n} != {h}*{w}")
    return final_linear.transpose(1, 2).reshape(b, c, h, w)


def dit_groups(graph: Graph) -> list[tuple[int, int]]:
    """Return row groups: top-level+text (one group), each main block, final."""
    import re

    groups: list[tuple[int, int]] = []
    start = 0
    current_layer: int | None = None
    in_final = False
    for index, row in enumerate(graph.rows):
        m = re.match(r"L(\d+)\.", row.row_id)
        if row.row_id.startswith("final_") or row.row_id in {"head_modulation_affine"}:
            if not in_final:
                if index > start:
                    groups.append((start, index))
                start = index
                in_final = True
            current_layer = None
            continue
        if in_final:
            continue
        layer = int(m.group(1)) if m else None
        if layer is not None:
            if current_layer is None:
                # close top group
                if index > start:
                    groups.append((start, index))
                start = index
                current_layer = layer
            elif layer != current_layer:
                groups.append((start, index))
                start = index
                current_layer = layer
    if start < len(graph.rows):
        groups.append((start, len(graph.rows)))
    return groups
