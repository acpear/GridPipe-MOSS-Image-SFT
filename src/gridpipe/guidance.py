"""CFG/SLG guidance and Euler integration rows."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch

from .graph import Graph, Row, build_graph

RowFn = Callable[
    [dict[str, torch.Tensor], dict[str, torch.Tensor], Any], dict[str, torch.Tensor]
]


def _R(
    row_id: str,
    ins: Mapping[str, str],
    outs: Mapping[str, str],
    fn: RowFn,
    params: Mapping[str, Any] | None = None,
) -> Row:
    """Create a guidance row from logical-to-state name maps."""
    return Row(
        row_id=row_id,
        name=row_id,
        kind="A",
        inputs=tuple(ins),
        outputs=tuple(outs),
        input_states=tuple(ins.values()),
        output_states=tuple(outs.values()),
        fn=fn,
        params=dict(params or {}),
    )


def build_guidance_rows(
    *, guidance_scale: float = 3.0, slg_scale: float = 0.0, mode: str = "cfg"
) -> Graph:
    """Build the guidance + Euler rows.

    mode:
      cfg      use uncond + cfg * (cond - uncond)               (cfg != 1)
      slg      use cond_skip + slg * (cond - cond_skip)          (cfg == 1, SLG only)
      cfg_slg  CFG plus SLG correction                           (cfg != 1, SLG active)
      cond     use cond directly                                 (cfg == 1, no SLG)
    """
    cfg = float(guidance_scale)
    slg = float(slg_scale)
    rows: list[Row] = []
    keep: set[str] = {"prediction", "next_latent", "latents"}
    if mode == "cfg":
        rows.append(
            _R(
                "cfg_join",
                {"cond": "cond", "uncond": "uncond"},
                {"prediction": "prediction"},
                lambda inp, w, c: {
                    "prediction": inp["uncond"].float()
                    + cfg * (inp["cond"].float() - inp["uncond"].float())
                },
                {"guidance_scale": cfg},
            )
        )
        keep.update({"cond", "uncond"})
    elif mode == "slg":
        rows.append(
            _R(
                "slg_join",
                {"cond": "cond", "cond_skip": "cond_skip"},
                {"prediction": "prediction"},
                lambda inp, w, c: {
                    "prediction": inp["cond_skip"].float()
                    + slg * (inp["cond"].float() - inp["cond_skip"].float())
                },
                {"slg_scale": slg},
            )
        )
        keep.update({"cond", "cond_skip"})
    elif mode == "cfg_slg":
        rows.append(
            _R(
                "cfg_slg_join",
                {"cond": "cond", "uncond": "uncond", "cond_skip": "cond_skip"},
                {"prediction": "prediction"},
                lambda inp, w, c: {
                    "prediction": (
                        inp["uncond"].float()
                        + cfg * (inp["cond"].float() - inp["uncond"].float())
                        + slg * (inp["cond"].float() - inp["cond_skip"].float())
                    )
                },
                {"guidance_scale": cfg, "slg_scale": slg},
            )
        )
        keep.update({"cond", "uncond", "cond_skip"})
    elif mode == "cond":
        rows.append(
            _R(
                "cond_join",
                {"cond": "cond"},
                {"prediction": "prediction"},
                lambda inp, w, c: {"prediction": inp["cond"]},
            )
        )
        keep.add("cond")
    else:
        raise ValueError(f"unknown guidance mode: {mode}")

    rows.append(
        _R(
            "euler_step",
            {
                "latents": "latents",
                "prediction": "prediction",
                "sigma": "sigma",
                "sigma_next": "sigma_next",
            },
            {"next_latent": "next_latent"},
            lambda inp, w, c: {
                "next_latent": inp["latents"].float()
                + (inp["sigma_next"].float() - inp["sigma"].float())
                * inp["prediction"].float()
            },
        )
    )
    return build_graph(rows, keep=keep)
