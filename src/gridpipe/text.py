"""Qwen3.5 text-encoder row graph for MOSS-Image.

The graph maps token IDs to the text embeddings consumed by the DiT. It follows
the Qwen3.5 text-only forward path: 32 layers (24 GDN and 8 full attention) and
a final RMSNorm. The checkpoint prefix is ``language_model.``; visual weights
are unused. The output is ``{"hidden"}`` with shape ``[1, S, 4096]`` in bf16,
with sequence length derived from runtime inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn import functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    apply_rotary_pos_emb,
    causal_conv1d_fn,
    torch_chunk_gated_delta_rule,
)

from .graph import Graph, Row, build_graph

TEXT_WEIGHT_PREFIX = "language_model"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _mrope_section(value: Any) -> tuple[int, int, int]:
    """Validate and normalize the three M-RoPE section sizes."""
    items = tuple(int(item) for item in value)
    if len(items) != 3:
        raise ValueError(f"mrope_section must have 3 entries, got {items!r}")
    return items[0], items[1], items[2]


@dataclass(frozen=True)
class TextConfig:
    """Text-encoder geometry, normalized from a Qwen3.5 config object/dict.

    Defaults match the T2I MOSS-Image text encoder (Qwen3.5-9B text backbone:
    4096 hidden, 32 layers, 24 GDN + 8 full attention, 16 q heads / 4 kv heads,
    head_dim 256, partial RoPE 0.25).  ``layer_types`` defaults to the
    ``full_attention_interval=4`` schedule.
    """

    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    layer_types: tuple[str, ...] | None = None
    full_attention_interval: int = 4
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 0.25
    mrope_section: tuple[int, int, int] = (11, 11, 10)
    mrope_interleaved: bool = True
    linear_conv_kernel_dim: int = 4
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    gdn_chunk_size: int = 64
    attention_bias: bool = False
    attn_output_gate: bool = True

    def __post_init__(self) -> None:
        if self.layer_types is None:
            if self.full_attention_interval <= 0:
                raise ValueError("full_attention_interval must be positive")
            layer_types = tuple(
                "full_attention"
                if (i + 1) % self.full_attention_interval == 0
                else "linear_attention"
                for i in range(self.num_hidden_layers)
            )
        else:
            layer_types = tuple(str(x) for x in self.layer_types)
        object.__setattr__(self, "layer_types", layer_types)
        object.__setattr__(self, "mrope_section", _mrope_section(self.mrope_section))

        if len(layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(layer_types)} entries, expected {self.num_hidden_layers}"
            )
        unknown = set(layer_types) - {"linear_attention", "full_attention"}
        if unknown:
            raise ValueError(f"unsupported layer types: {sorted(unknown)}")
        if self.hidden_act != "silu":
            raise NotImplementedError(
                f"only silu is supported, got hidden_act={self.hidden_act!r}"
            )
        if self.attention_bias:
            raise NotImplementedError(
                "attention_bias is not supported; the text checkpoint is bias-free"
            )
        if not self.attn_output_gate:
            raise NotImplementedError("only attn_output_gate=True is supported")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("attention head counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )
        if self.linear_num_key_heads <= 0 or self.linear_num_value_heads <= 0:
            raise ValueError("linear attention head counts must be positive")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError(
                "linear_num_value_heads must be divisible by linear_num_key_heads"
            )
        if self.head_dim <= 0 or self.hidden_size <= 0 or self.intermediate_size <= 0:
            raise ValueError("model dimensions must be positive")
        if not 0.0 < self.partial_rotary_factor <= 1.0:
            raise ValueError("partial_rotary_factor must be in (0, 1]")
        if self.rotary_dim % 2:
            raise ValueError(f"rotary dim {self.rotary_dim} must be even")
        if len(self.mrope_section) != 3:
            raise ValueError("mrope_section must have three entries")

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def attention_scaling(self) -> float:
        return self.head_dim**-0.5

    @property
    def layer_type_list(self) -> tuple[str, ...]:
        """Return the resolved layer schedule (validated by ``__post_init__``)."""
        if self.layer_types is None:
            raise RuntimeError("TextConfig.layer_types was not normalized")
        return self.layer_types

    @classmethod
    def from_any(cls, config: Any) -> TextConfig:
        """Normalize a HF config, a text_config, a TextConfig or a mapping."""
        if isinstance(config, cls):
            return config
        if isinstance(config, Mapping):
            raw = dict(config)
            if isinstance(raw.get("text_config"), Mapping):
                raw = dict(raw["text_config"])
            return cls._from_mapping(raw)

        # Full Qwen3_5Config wraps the text config as ``.text_config``.
        text_config = getattr(config, "text_config", None)
        if text_config is not None:
            config = text_config
        rope = getattr(config, "rope_parameters", None) or {}
        layer_types = getattr(config, "layer_types", None)
        hidden_size = int(config.hidden_size)
        num_heads = int(config.num_attention_heads)
        mamba_dtype = getattr(config, "mamba_ssm_dtype", None)
        if mamba_dtype not in (None, "float32"):
            raise NotImplementedError(
                f"GDN decay must be fp32, got mamba_ssm_dtype={mamba_dtype!r}"
            )
        rope_type = _rope_get(rope, "rope_type", "default")
        if rope_type != "default":
            raise NotImplementedError(
                f"only rope_type='default' is supported, got {rope_type!r}"
            )
        return cls(
            hidden_size=hidden_size,
            intermediate_size=int(config.intermediate_size),
            num_hidden_layers=int(config.num_hidden_layers),
            num_attention_heads=num_heads,
            num_key_value_heads=int(config.num_key_value_heads),
            head_dim=int(getattr(config, "head_dim", None) or hidden_size // num_heads),
            hidden_act=str(getattr(config, "hidden_act", "silu")),
            rms_norm_eps=float(getattr(config, "rms_norm_eps", 1e-6)),
            vocab_size=int(getattr(config, "vocab_size", 248320)),
            layer_types=tuple(layer_types) if layer_types is not None else None,
            full_attention_interval=int(getattr(config, "full_attention_interval", 4)),
            rope_theta=float(
                _rope_get(rope, "rope_theta", getattr(config, "rope_theta", 10000000.0))
            ),
            partial_rotary_factor=float(
                _rope_get(
                    rope,
                    "partial_rotary_factor",
                    getattr(config, "partial_rotary_factor", 1.0),
                )
            ),
            mrope_section=_mrope_section(
                _rope_get(rope, "mrope_section", (11, 11, 10))
            ),
            mrope_interleaved=bool(_rope_get(rope, "mrope_interleaved", True)),
            linear_conv_kernel_dim=int(getattr(config, "linear_conv_kernel_dim", 4)),
            linear_num_key_heads=int(getattr(config, "linear_num_key_heads", 16)),
            linear_num_value_heads=int(getattr(config, "linear_num_value_heads", 32)),
            linear_key_head_dim=int(getattr(config, "linear_key_head_dim", 128)),
            linear_value_head_dim=int(getattr(config, "linear_value_head_dim", 128)),
            attention_bias=bool(getattr(config, "attention_bias", False)),
            attn_output_gate=bool(getattr(config, "attn_output_gate", True)),
        )

    @classmethod
    def from_pretrained(cls, model_dir: str) -> TextConfig:
        """Load and normalize ``AutoConfig``'s ``text_config`` from a checkpoint directory."""
        from transformers import AutoConfig

        return cls.from_any(
            AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
        )

    @classmethod
    def _from_mapping(cls, raw: Mapping[str, Any]) -> TextConfig:
        rope = raw.get("rope_parameters") or {}
        layer_types = raw.get("layer_types")
        hidden_size = int(raw["hidden_size"])
        num_heads = int(raw["num_attention_heads"])
        mamba_dtype = raw.get("mamba_ssm_dtype")
        if mamba_dtype not in (None, "float32"):
            raise NotImplementedError(
                f"GDN decay must be fp32, got mamba_ssm_dtype={mamba_dtype!r}"
            )
        rope_type = _rope_get(rope, "rope_type", "default")
        if rope_type != "default":
            raise NotImplementedError(
                f"only rope_type='default' is supported, got {rope_type!r}"
            )
        return cls(
            hidden_size=hidden_size,
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=num_heads,
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=int(raw.get("head_dim") or hidden_size // num_heads),
            hidden_act=str(raw.get("hidden_act", "silu")),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            vocab_size=int(raw.get("vocab_size", 248320)),
            layer_types=tuple(layer_types) if layer_types is not None else None,
            full_attention_interval=int(raw.get("full_attention_interval", 4)),
            rope_theta=float(
                _rope_get(rope, "rope_theta", raw.get("rope_theta", 10000000.0))
            ),
            partial_rotary_factor=float(
                _rope_get(
                    rope, "partial_rotary_factor", raw.get("partial_rotary_factor", 1.0)
                )
            ),
            mrope_section=_mrope_section(
                _rope_get(rope, "mrope_section", (11, 11, 10))
            ),
            mrope_interleaved=bool(_rope_get(rope, "mrope_interleaved", True)),
            linear_conv_kernel_dim=int(raw.get("linear_conv_kernel_dim", 4)),
            linear_num_key_heads=int(raw.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(raw.get("linear_num_value_heads", 32)),
            linear_key_head_dim=int(raw.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(raw.get("linear_value_head_dim", 128)),
            attention_bias=bool(raw.get("attention_bias", False)),
            attn_output_gate=bool(raw.get("attn_output_gate", True)),
        )


def _rope_get(rope: Any, key: str, default: Any) -> Any:
    """Read a rotary setting from a mapping or object."""
    if isinstance(rope, Mapping):
        return rope.get(key, default)
    return getattr(rope, key, default)


# ---------------------------------------------------------------------------
# Functional operations matching the Qwen3.5 text model
# ---------------------------------------------------------------------------


def _rmsnorm_zero_centered(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """RMSNorm in fp32 with affine ``(1 + weight)``, cast back to the input dtype."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    y = y * (1.0 + weight.float())
    return y.type_as(x)


def _rmsnorm_gated(
    hidden: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Gated RMSNorm with the Qwen3.5 dtype order."""
    input_dtype = hidden.dtype
    h = hidden.to(torch.float32)
    variance = h.pow(2).mean(-1, keepdim=True)
    h = h * torch.rsqrt(variance + eps)
    h = weight * h.to(input_dtype)
    h = h * F.silu(gate.to(torch.float32))
    return h.to(input_dtype)


def _embed_tokens(
    input_ids: torch.Tensor, weight: torch.Tensor, ctx: Any
) -> torch.Tensor:
    """Embed token IDs and validate the lane text length."""
    if input_ids.ndim != 1:
        raise ValueError(
            f"input_ids state must be 1D, got shape {tuple(input_ids.shape)}"
        )
    if input_ids.dtype not in (torch.int64, torch.int32):
        raise TypeError(f"input_ids must be an integer tensor, got {input_ids.dtype}")
    meta_length = ctx.lane.meta.get("text_length") if ctx is not None else None
    if meta_length is not None and int(meta_length) != int(input_ids.shape[0]):
        raise ValueError(
            f"lane {ctx.lane.key!r} text_length={meta_length} does not match input_ids length {input_ids.shape[0]}"
        )
    return F.embedding(input_ids.unsqueeze(0), weight)


def _make_inv_freq(cfg: TextConfig) -> torch.Tensor:
    """CPU fp32 inverse frequencies for rotary embeddings."""
    dim = cfg.rotary_dim
    return 1.0 / (
        cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    )


def _rope_cos_sin(
    x: torch.Tensor, cfg: TextConfig, inv_freq_cpu: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build text rotary cos/sin tables.

    The three M-RoPE grids share the same text positions.
    """
    batch, seq_len = x.shape[0], x.shape[1]
    device = x.device
    position_ids = (
        torch.arange(seq_len, device=device).view(1, 1, -1).expand(3, batch, -1)
    )
    inv_freq = inv_freq_cpu.to(device=device, dtype=torch.float32)
    freqs = position_ids[..., None].float() * inv_freq
    cos = freqs.cos()
    sin = freqs.sin()

    def _recompose(freq: torch.Tensor) -> torch.Tensor:
        thw = freq[0].clone()
        for dim, offset in enumerate((1, 2), start=1):
            length = cfg.mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            thw[..., idx] = freq[dim, ..., idx]
        return torch.cat((thw, thw), dim=-1)

    cos = _recompose(cos)
    sin = _recompose(sin)
    return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def _causal_conv1d(
    mixed_qkv: torch.Tensor, weight: torch.Tensor, activation: str
) -> torch.Tensor:
    """Depthwise causal convolution (pad 3, crop) followed by SiLU."""
    x = mixed_qkv.transpose(1, 2)  # [B, conv_dim, S]
    conv_w = weight.squeeze(1)  # [conv_dim, kernel]
    out = causal_conv1d_fn(x, conv_w, None, activation=activation)
    return out.transpose(1, 2)  # [B, S, conv_dim]


def _split_qkv(conv_out: torch.Tensor, cfg: TextConfig) -> dict[str, torch.Tensor]:
    """Split GDN convolution output into q, k, and v head views."""
    query, key, value = conv_out.split(
        [cfg.key_dim, cfg.key_dim, cfg.value_dim], dim=-1
    )
    batch, seq_len, _ = conv_out.shape
    return {
        "q": query.reshape(
            batch, seq_len, cfg.linear_num_key_heads, cfg.linear_key_head_dim
        ),
        "k": key.reshape(
            batch, seq_len, cfg.linear_num_key_heads, cfg.linear_key_head_dim
        ),
        "v": value.reshape(
            batch, seq_len, cfg.linear_num_value_heads, cfg.linear_value_head_dim
        ),
    }


def _gdn_gate(
    a: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor
) -> torch.Tensor:
    """Compute the GDN decay gate."""
    return -A_log.float().exp() * F.softplus(a.float() + dt_bias)


def _delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    cfg: TextConfig,
) -> torch.Tensor:
    """Chunked gated delta-rule update via the Transformers helper."""
    out, _final_state = torch_chunk_gated_delta_rule(
        query,
        key,
        value,
        g=g,
        beta=beta,
        chunk_size=cfg.gdn_chunk_size,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
    )
    return out


def _gated_norm(
    dr_out: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, cfg: TextConfig
) -> torch.Tensor:
    """Apply gated RMSNorm to the delta-rule output."""
    batch, seq_len = dr_out.shape[0], dr_out.shape[1]
    hidden = dr_out.reshape(-1, cfg.linear_value_head_dim)
    gate = z.reshape(-1, cfg.linear_value_head_dim)
    y = _rmsnorm_gated(hidden, gate, weight, cfg.rms_norm_eps)
    return y.reshape(batch, seq_len, -1)


def _qg_split(q_proj: torch.Tensor, cfg: TextConfig) -> dict[str, torch.Tensor]:
    """Split the query projection into query and output-gate features."""
    batch, seq_len, _ = q_proj.shape
    query, gate = torch.chunk(
        q_proj.view(batch, seq_len, -1, cfg.head_dim * 2), 2, dim=-1
    )
    return {"query": query, "gate": gate.reshape(batch, seq_len, -1)}


def _q_norm(query: torch.Tensor, weight: torch.Tensor, cfg: TextConfig) -> torch.Tensor:
    """Apply query RMSNorm and move heads to dim 1."""
    return _rmsnorm_zero_centered(query, weight, cfg.rms_norm_eps).transpose(1, 2)


def _k_norm(
    k_proj: torch.Tensor, weight: torch.Tensor, cfg: TextConfig
) -> torch.Tensor:
    """Apply key RMSNorm and move heads to dim 1."""
    batch, seq_len, _ = k_proj.shape
    k = k_proj.view(batch, seq_len, cfg.num_key_value_heads, cfg.head_dim)
    return _rmsnorm_zero_centered(k, weight, cfg.rms_norm_eps).transpose(1, 2)


def _v_proj(
    normed: torch.Tensor, weight: torch.Tensor, cfg: TextConfig
) -> torch.Tensor:
    """Project value features and move heads to dim 1."""
    v = F.linear(normed, weight)
    batch, seq_len, _ = v.shape
    return v.view(batch, seq_len, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)


def _rope_apply(
    qn: torch.Tensor, kn: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Apply partial RoPE to query and key."""
    qr, kr = apply_rotary_pos_emb(qn, kn, cos, sin)
    return {"qr": qr, "kr": kr}


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads for grouped-query attention."""
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _sdpa_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cfg: TextConfig
) -> torch.Tensor:
    """Attention for one unpadded, cache-free prompt.

    Groups with GQA are expanded by SDPA; other groups use ``repeat_kv``.
    """
    seq_len = q.shape[2]
    groups = cfg.num_key_value_groups
    use_gqa = groups > 1 and cfg.head_dim <= 256
    if groups > 1 and not use_gqa:
        k = _repeat_kv(k, groups)
        v = _repeat_kv(v, groups)
    kwargs: dict[str, Any] = {
        "attn_mask": None,
        "dropout_p": 0.0,
        "scale": cfg.attention_scaling,
        "is_causal": seq_len > 1,
    }
    if use_gqa:
        kwargs["enable_gqa"] = True
    return F.scaled_dot_product_attention(q, k, v, **kwargs)


def _attn_post_layout_gate(attn: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Restore token layout and apply the sigmoid gate."""
    batch, heads, seq_len, head_dim = attn.shape
    flat = attn.transpose(1, 2).contiguous().reshape(batch, seq_len, heads * head_dim)
    return flat * torch.sigmoid(gate)


def _swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Apply SiLU(gate) * up."""
    return F.silu(gate) * up


# ---------------------------------------------------------------------------
# Row helper
# ---------------------------------------------------------------------------


def _R(
    row_id: str,
    kind: str,
    *,
    ins: dict[str, str] | None = None,
    outs: dict[str, str] | None = None,
    weights: tuple[str, ...] = (),
    fn: Any,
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
# Layer row builders
# ---------------------------------------------------------------------------


def _mlp_rows(cfg: TextConfig, p: str, wp: str, h1: str, x_out: str) -> list[Row]:
    """post_attention_layernorm + MLP + residual add (shared by both layer types)."""
    n2 = f"{p}.n2"
    mlp_gate = f"{p}.mlp_gate"
    mlp_up = f"{p}.mlp_up"
    mlp_act = f"{p}.mlp_act"
    mlp_out = f"{p}.mlp_out"
    rows: list[Row] = []
    rows.append(
        _R(
            f"{p}.post_attention_layernorm",
            "W-NORM",
            weights=(f"{wp}.post_attention_layernorm.weight",),
            ins={"x": h1},
            outs={"n2": n2},
            fn=lambda inp, w, c: {
                "n2": _rmsnorm_zero_centered(
                    inp["x"],
                    w[f"{wp}.post_attention_layernorm.weight"],
                    cfg.rms_norm_eps,
                )
            },
        )
    )
    rows.append(
        _R(
            f"{p}.mlp.gate_proj",
            "W-LIN",
            weights=(f"{wp}.mlp.gate_proj.weight",),
            ins={"x": n2},
            outs={"gate": mlp_gate},
            fn=lambda inp, w, c: {
                "gate": F.linear(inp["x"], w[f"{wp}.mlp.gate_proj.weight"])
            },
        )
    )
    rows.append(
        _R(
            f"{p}.mlp.up_proj",
            "W-LIN",
            weights=(f"{wp}.mlp.up_proj.weight",),
            ins={"x": n2},
            outs={"up": mlp_up},
            fn=lambda inp, w, c: {
                "up": F.linear(inp["x"], w[f"{wp}.mlp.up_proj.weight"])
            },
        )
    )
    rows.append(
        _R(
            f"{p}.mlp.swiglu",
            "Z-ACT",
            ins={"gate": mlp_gate, "up": mlp_up},
            outs={"act": mlp_act},
            fn=lambda inp, w, c: {"act": _swiglu(inp["gate"], inp["up"])},
        )
    )
    rows.append(
        _R(
            f"{p}.mlp.down_proj",
            "W-LIN",
            weights=(f"{wp}.mlp.down_proj.weight",),
            ins={"act": mlp_act},
            outs={"out": mlp_out},
            fn=lambda inp, w, c: {
                "out": F.linear(inp["act"], w[f"{wp}.mlp.down_proj.weight"])
            },
        )
    )
    rows.append(
        _R(
            f"{p}.residual_add_mlp",
            "Z-MERGE",
            ins={"x": h1, "mlp": mlp_out},
            outs={"x_out": x_out},
            fn=lambda inp, w, c: {"x_out": inp["x"] + inp["mlp"]},
        )
    )
    return rows


def _gdn_layer_rows(cfg: TextConfig, layer: int, x_in: str, x_out: str) -> list[Row]:
    """Build rows for one GDN layer."""
    p = f"L{layer}"
    wp = f"{TEXT_WEIGHT_PREFIX}.layers.{layer}"
    n1 = f"{p}.n1"
    mixed_qkv = f"{p}.mixed_qkv"
    z = f"{p}.z"
    b = f"{p}.b"
    a = f"{p}.a"
    conv = f"{p}.conv"
    q = f"{p}.q"
    k = f"{p}.k"
    v = f"{p}.v"
    beta = f"{p}.beta"
    g = f"{p}.g"
    dr = f"{p}.dr"
    gated = f"{p}.gated"
    mixer = f"{p}.mixer"
    h1 = f"{p}.h1"

    rows: list[Row] = []
    rows.append(
        _R(
            f"{p}.input_layernorm",
            "W-NORM",
            weights=(f"{wp}.input_layernorm.weight",),
            ins={"x": x_in},
            outs={"n1": n1},
            fn=lambda inp, w, c: {
                "n1": _rmsnorm_zero_centered(
                    inp["x"], w[f"{wp}.input_layernorm.weight"], cfg.rms_norm_eps
                )
            },
        )
    )
    rows.append(
        _R(
            f"{p}.linear_attn.in_proj_qkv",
            "W-LIN",
            weights=(f"{wp}.linear_attn.in_proj_qkv.weight",),
            ins={"x": n1},
            outs={"mixed_qkv": mixed_qkv},
            fn=lambda inp, w, c: {
                "mixed_qkv": F.linear(
                    inp["x"], w[f"{wp}.linear_attn.in_proj_qkv.weight"]
                )
            },
        )
    )
    rows.append(
        _R(
            f"{p}.linear_attn.in_proj_z",
            "W-LIN",
            weights=(f"{wp}.linear_attn.in_proj_z.weight",),
            ins={"x": n1},
            outs={"z": z},
            fn=lambda inp, w, c: {
                "z": F.linear(inp["x"], w[f"{wp}.linear_attn.in_proj_z.weight"])
            },
        )
    )
    rows.append(
        _R(
            f"{p}.linear_attn.in_proj_b",
            "W-LIN",
            weights=(f"{wp}.linear_attn.in_proj_b.weight",),
            ins={"x": n1},
            outs={"b": b},
            fn=lambda inp, w, c: {
                "b": F.linear(inp["x"], w[f"{wp}.linear_attn.in_proj_b.weight"])
            },
        )
    )
    rows.append(
        _R(
            f"{p}.linear_attn.in_proj_a",
            "W-LIN",
            weights=(f"{wp}.linear_attn.in_proj_a.weight",),
            ins={"x": n1},
            outs={"a": a},
            fn=lambda inp, w, c: {
                "a": F.linear(inp["x"], w[f"{wp}.linear_attn.in_proj_a.weight"])
            },
        )
    )
    rows.append(
        _R(
            f"{p}.linear_attn.conv1d",
            "W-CONV",
            weights=(f"{wp}.linear_attn.conv1d.weight",),
            ins={"mixed_qkv": mixed_qkv},
            outs={"conv": conv},
            fn=lambda inp, w, c: {
                "conv": _causal_conv1d(
                    inp["mixed_qkv"],
                    w[f"{wp}.linear_attn.conv1d.weight"],
                    cfg.hidden_act,
                )
            },
        )
    )
    rows.append(
        _R(
            f"{p}.linear_attn.qkv_split",
            "Z-SPLIT",
            ins={"conv": conv},
            outs={"q": q, "k": k, "v": v},
            fn=lambda inp, w, c: _split_qkv(inp["conv"], cfg),
        )
    )
    rows.append(
        _R(
            f"{p}.linear_attn.beta",
            "Z-ACT",
            ins={"b": b},
            outs={"beta": beta},
            fn=lambda inp, w, c: {"beta": inp["b"].sigmoid()},
        )
    )
    rows.append(
        _R(
            f"{p}.linear_attn.gate",
            "W-AUX",
            weights=(f"{wp}.linear_attn.A_log", f"{wp}.linear_attn.dt_bias"),
            ins={"a": a},
            outs={"g": g},
            fn=lambda inp, w, c: {
                "g": _gdn_gate(
                    inp["a"],
                    w[f"{wp}.linear_attn.A_log"],
                    w[f"{wp}.linear_attn.dt_bias"],
                )
            },
        )
    )
    rows.append(
        _R(
            f"{p}.linear_attn.delta_rule",
            "Z-DELTA",
            ins={"q": q, "k": k, "v": v, "beta": beta, "g": g},
            outs={"dr": dr},
            fn=lambda inp, w, c: {
                "dr": _delta_rule(
                    inp["q"], inp["k"], inp["v"], inp["beta"], inp["g"], cfg
                )
            },
        )
    )
    rows.append(
        _R(
            f"{p}.linear_attn.gated_norm",
            "W-GNORM",
            weights=(f"{wp}.linear_attn.norm.weight",),
            ins={"dr": dr, "z": z},
            outs={"gated": gated},
            fn=lambda inp, w, c: {
                "gated": _gated_norm(
                    inp["dr"], inp["z"], w[f"{wp}.linear_attn.norm.weight"], cfg
                )
            },
        )
    )
    rows.append(
        _R(
            f"{p}.linear_attn.out_proj",
            "W-LIN",
            weights=(f"{wp}.linear_attn.out_proj.weight",),
            ins={"gated": gated},
            outs={"mixer": mixer},
            fn=lambda inp, w, c: {
                "mixer": F.linear(inp["gated"], w[f"{wp}.linear_attn.out_proj.weight"])
            },
        )
    )
    rows.append(
        _R(
            f"{p}.residual_add_mixer",
            "Z-MERGE",
            ins={"x": x_in, "mixer": mixer},
            outs={"h1": h1},
            fn=lambda inp, w, c: {"h1": inp["x"] + inp["mixer"]},
        )
    )
    rows.extend(_mlp_rows(cfg, p, wp, h1=h1, x_out=x_out))
    return rows


def _full_attention_layer_rows(
    cfg: TextConfig, layer: int, x_in: str, x_out: str
) -> list[Row]:
    """Build rows for one full-attention layer."""
    p = f"L{layer}"
    wp = f"{TEXT_WEIGHT_PREFIX}.layers.{layer}"
    n1 = f"{p}.n1"
    q_proj = f"{p}.q_proj"
    query = f"{p}.query"
    gate = f"{p}.gate"
    qn = f"{p}.qn"
    k_proj = f"{p}.k_proj"
    kn = f"{p}.kn"
    v = f"{p}.v"
    qr = f"{p}.qr"
    kr = f"{p}.kr"
    attn = f"{p}.attn"
    gated = f"{p}.gated"
    mixer = f"{p}.mixer"
    h1 = f"{p}.h1"

    rows: list[Row] = []
    rows.append(
        _R(
            f"{p}.input_layernorm",
            "W-NORM",
            weights=(f"{wp}.input_layernorm.weight",),
            ins={"x": x_in},
            outs={"n1": n1},
            fn=lambda inp, w, c: {
                "n1": _rmsnorm_zero_centered(
                    inp["x"], w[f"{wp}.input_layernorm.weight"], cfg.rms_norm_eps
                )
            },
        )
    )
    rows.append(
        _R(
            f"{p}.self_attn.q_proj",
            "W-LIN",
            weights=(f"{wp}.self_attn.q_proj.weight",),
            ins={"x": n1},
            outs={"q_proj": q_proj},
            fn=lambda inp, w, c: {
                "q_proj": F.linear(inp["x"], w[f"{wp}.self_attn.q_proj.weight"])
            },
        )
    )
    rows.append(
        _R(
            f"{p}.self_attn.qg_split",
            "Z-SPLIT",
            ins={"q_proj": q_proj},
            outs={"query": query, "gate": gate},
            fn=lambda inp, w, c: _qg_split(inp["q_proj"], cfg),
        )
    )
    rows.append(
        _R(
            f"{p}.self_attn.q_norm",
            "W-NORM",
            weights=(f"{wp}.self_attn.q_norm.weight",),
            ins={"query": query},
            outs={"qn": qn},
            fn=lambda inp, w, c: {
                "qn": _q_norm(inp["query"], w[f"{wp}.self_attn.q_norm.weight"], cfg)
            },
        )
    )
    rows.append(
        _R(
            f"{p}.self_attn.k_proj",
            "W-LIN",
            weights=(f"{wp}.self_attn.k_proj.weight",),
            ins={"x": n1},
            outs={"k_proj": k_proj},
            fn=lambda inp, w, c: {
                "k_proj": F.linear(inp["x"], w[f"{wp}.self_attn.k_proj.weight"])
            },
        )
    )
    rows.append(
        _R(
            f"{p}.self_attn.k_norm",
            "W-NORM",
            weights=(f"{wp}.self_attn.k_norm.weight",),
            ins={"k_proj": k_proj},
            outs={"kn": kn},
            fn=lambda inp, w, c: {
                "kn": _k_norm(inp["k_proj"], w[f"{wp}.self_attn.k_norm.weight"], cfg)
            },
        )
    )
    rows.append(
        _R(
            f"{p}.self_attn.v_proj",
            "W-LIN",
            weights=(f"{wp}.self_attn.v_proj.weight",),
            ins={"x": n1},
            outs={"v": v},
            fn=lambda inp, w, c: {
                "v": _v_proj(inp["x"], w[f"{wp}.self_attn.v_proj.weight"], cfg)
            },
        )
    )
    rows.append(
        _R(
            f"{p}.rope_apply",
            "Z-ROPE",
            ins={"qn": qn, "kn": kn, "cos": "rope_cos", "sin": "rope_sin"},
            outs={"qr": qr, "kr": kr},
            fn=lambda inp, w, c: _rope_apply(
                inp["qn"], inp["kn"], inp["cos"], inp["sin"]
            ),
        )
    )
    rows.append(
        _R(
            f"{p}.sdpa_attention",
            "Z-ATTN",
            ins={"qr": qr, "kr": kr, "v": v},
            outs={"attn": attn},
            fn=lambda inp, w, c: {
                "attn": _sdpa_attention(inp["qr"], inp["kr"], inp["v"], cfg)
            },
        )
    )
    rows.append(
        _R(
            f"{p}.attn_post_layout_gate",
            "Z-MERGE",
            ins={"attn": attn, "gate": gate},
            outs={"gated": gated},
            fn=lambda inp, w, c: {
                "gated": _attn_post_layout_gate(inp["attn"], inp["gate"])
            },
        )
    )
    rows.append(
        _R(
            f"{p}.self_attn.o_proj",
            "W-LIN",
            weights=(f"{wp}.self_attn.o_proj.weight",),
            ins={"gated": gated},
            outs={"mixer": mixer},
            fn=lambda inp, w, c: {
                "mixer": F.linear(inp["gated"], w[f"{wp}.self_attn.o_proj.weight"])
            },
        )
    )
    rows.append(
        _R(
            f"{p}.residual_add_mixer",
            "Z-MERGE",
            ins={"x": x_in, "mixer": mixer},
            outs={"h1": h1},
            fn=lambda inp, w, c: {"h1": inp["x"] + inp["mixer"]},
        )
    )
    rows.extend(_mlp_rows(cfg, p, wp, h1=h1, x_out=x_out))
    return rows


# ---------------------------------------------------------------------------
# Public graph builder / helpers
# ---------------------------------------------------------------------------


def build_text_rows(config: Any) -> Graph:
    """Build the Qwen3.5 text-encoder row graph.

    ``config`` may be an ``AutoConfig`` (``Qwen3_5Config``), its ``text_config``,
    a :class:`TextConfig`, or a mapping with the same fields. The graph consumes
    ``input_ids`` (1D long) and keeps ``{"hidden"}`` (``[1, S, 4096]`` bf16).
    """
    cfg = TextConfig.from_any(config)
    inv_freq_cpu = _make_inv_freq(cfg)

    rows: list[Row] = []
    rows.append(
        _R(
            "embed_tokens",
            "W-EMB",
            weights=(f"{TEXT_WEIGHT_PREFIX}.embed_tokens.weight",),
            ins={"input_ids": "input_ids"},
            outs={"embeds": "embeds"},
            fn=lambda inp, w, c: {
                "embeds": _embed_tokens(
                    inp["input_ids"], w[f"{TEXT_WEIGHT_PREFIX}.embed_tokens.weight"], c
                )
            },
        )
    )
    rows.append(
        _R(
            "position_rope_gen",
            "Z-ROPE",
            ins={"x": "embeds"},
            outs={"cos": "rope_cos", "sin": "rope_sin"},
            fn=lambda inp, w, c: dict(
                zip(("cos", "sin"), _rope_cos_sin(inp["x"], cfg, inv_freq_cpu))
            ),
        )
    )

    cur = "embeds"
    for layer, layer_type in enumerate(cfg.layer_type_list):
        out = f"L{layer}.out"
        if layer_type == "linear_attention":
            rows.extend(_gdn_layer_rows(cfg, layer, cur, out))
        else:
            rows.extend(_full_attention_layer_rows(cfg, layer, cur, out))
        cur = out

    rows.append(
        _R(
            "final_norm",
            "W-NORM",
            weights=(f"{TEXT_WEIGHT_PREFIX}.norm.weight",),
            ins={"x": cur},
            outs={"hidden": "hidden"},
            fn=lambda inp, w, c: {
                "hidden": _rmsnorm_zero_centered(
                    inp["x"], w[f"{TEXT_WEIGHT_PREFIX}.norm.weight"], cfg.rms_norm_eps
                )
            },
        )
    )
    return build_graph(rows, keep={"hidden"})


def owned_weight_keys(graph: Graph) -> set[str]:
    """Return every checkpoint key owned (fetched) by the graph's rows."""
    keys: set[str] = set()
    for row in graph.rows:
        keys.update(row.weights)
    return keys


def summarize_graph(graph: Graph) -> dict[str, Any]:
    """Small summary used by tests/reports (row counts + key ownership)."""
    weighted = [row for row in graph.rows if row.weights]
    per_layer: dict[str, dict[str, int]] = {}
    for row in graph.rows:
        if row.row_id.startswith("L") and "." in row.row_id:
            layer = row.row_id.split(".", 1)[0]
            entry = per_layer.setdefault(
                layer, {"rows": 0, "weighted": 0, "zero_weight": 0}
            )
            entry["rows"] += 1
            entry["weighted" if row.weights else "zero_weight"] += 1
    return {
        "rows": len(graph.rows),
        "weighted_rows": len(weighted),
        "zero_weight_rows": len(graph.rows) - len(weighted),
        "weight_keys": len(owned_weight_keys(graph)),
        "global_rows": [
            row.row_id for row in graph.rows if not row.row_id.startswith("L")
        ],
        "per_layer": per_layer,
        "keep": sorted(graph.keep),
    }
