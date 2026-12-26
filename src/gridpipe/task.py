"""Task configuration and validation for GridPipe image runs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

DIFFUSION_LAYERS = 42


def _as_layers(value: Any, name: str) -> tuple[int, ...]:
    """Validate and normalize layer indices."""
    if value is None:
        return ()
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of integer layer indices")
    out: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise TypeError(f"{name} entries must be integers")
        if not 0 <= item < DIFFUSION_LAYERS:
            raise ValueError(f"{name} entries must be in [0, {DIFFUSION_LAYERS})")
        out.append(item)
    return tuple(sorted(set(out)))


@dataclass
class Task:
    width: int = 1024
    height: int = 1024
    steps: int = 50
    positive: str = ""
    negative: str = ""
    name: str = "Task"
    uuid: UUID = field(default_factory=uuid4)
    cfg_factor: float = 3.0
    cfg_layers: tuple[int, ...] = (22,)
    slg_factor: float = 0.0
    slg_layers: tuple[int, ...] = ()
    slg_start: float = 0.0
    slg_stop: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.uuid, UUID):
            try:
                self.uuid = UUID(str(self.uuid))
            except Exception as exc:
                raise TypeError("uuid must be a UUID") from exc
        for attr, multiple in (("width", 16), ("height", 16)):
            value = getattr(self, attr)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                or value % multiple
            ):
                raise ValueError(f"{attr} must be a positive multiple of {multiple}")
        if (
            isinstance(self.steps, bool)
            or not isinstance(self.steps, int)
            or self.steps <= 0
        ):
            raise ValueError("steps must be a positive integer")
        for attr in ("positive", "negative", "name"):
            if not isinstance(getattr(self, attr), str):
                raise TypeError(f"{attr} must be a string")
        for attr in ("cfg_factor", "slg_factor"):
            value = float(getattr(self, attr))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{attr} must be finite and nonnegative")
            setattr(self, attr, value)
        self.cfg_layers = _as_layers(self.cfg_layers, "cfg_layers")
        self.slg_layers = _as_layers(self.slg_layers, "slg_layers")
        for attr in ("slg_start", "slg_stop"):
            value = float(getattr(self, attr))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{attr} must be in [0, 1]")
            setattr(self, attr, value)
        if not self.slg_start <= self.slg_stop:
            raise ValueError("slg_start must be <= slg_stop")

    @property
    def seed(self) -> int:
        return self.uuid.int % (2**53)

    @property
    def id(self) -> str:
        return str(self.uuid)

    def to_spec(self, ordinal: int = 0) -> dict[str, Any]:
        return {
            "id": str(self.uuid),
            "name": self.name,
            "prompt": self.positive,
            "negative_prompt": self.negative,
            "width": self.width,
            "height": self.height,
            "steps": self.steps,
            "guidance_scale": float(self.cfg_factor),
            "shift": 5.0,
            "seed": int(self.seed),
            "uncond_skip_layers": list(self.cfg_layers),
            "slg_factor": float(self.slg_factor),
            "slg_layers": list(self.slg_layers),
            "slg_start": float(self.slg_start),
            "slg_stop": float(self.slg_stop),
            "max_sequence_length": 4096,
            "ordinal": int(ordinal),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "steps": self.steps,
            "positive": self.positive,
            "negative": self.negative,
            "name": self.name,
            "uuid": str(self.uuid),
            "cfg_factor": self.cfg_factor,
            "cfg_layers": list(self.cfg_layers),
            "slg_factor": self.slg_factor,
            "slg_layers": list(self.slg_layers),
            "slg_start": self.slg_start,
            "slg_stop": self.slg_stop,
        }
