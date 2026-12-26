"""Graph model, weight store, and row runner.

A row is one operation. A lane is one task, prompt, or branch. Rows execute in
order, so each row's weights are loaded once and shared across active lanes.
``GraphRunner`` runs an explicit FETCH/DECODE/MEMORY/EXECUTE/WRITEBACK loop over
host-side states; ``gridpipe.executor`` provides the GPU path.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

# Make the CUDA allocator more tolerant of fragmentation.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


# ---------------------------------------------------------------------------
# Graph description
# ---------------------------------------------------------------------------


@dataclass
class Row:
    """One operation in a row graph."""

    row_id: str
    name: str
    fn: Callable[
        [dict[str, torch.Tensor], dict[str, torch.Tensor], RowContext],
        dict[str, torch.Tensor],
    ]
    kind: str = "op"
    weights: tuple[str, ...] = ()
    # Logical names seen by ``fn`` (its input/output dict keys).
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    # Actual persistent state names in the lane namespace.  When omitted they
    # equal the logical names.  This lets a row say
    #   input_states=("L3.out",), inputs=("x",)
    # and keep its function readable.
    input_states: tuple[str, ...] | None = None
    output_states: tuple[str, ...] | None = None
    params: dict[str, Any] = field(default_factory=dict)
    # optional pre/post hooks for tests or diagnostics
    on_fetch: Callable[[Row, RowContext], None] | None = None
    on_decode: Callable[[Row, RowContext], None] | None = None
    on_memory: Callable[[Row, RowContext, list[str]], None] | None = None
    on_execute: Callable[[Row, RowContext], None] | None = None
    on_writeback: Callable[[Row, RowContext, list[str]], None] | None = None

    def in_states(self) -> tuple[str, ...]:
        return self.input_states if self.input_states is not None else self.inputs

    def out_states(self) -> tuple[str, ...]:
        return self.output_states if self.output_states is not None else self.outputs


@dataclass
class Lane:
    """One task column.

    ``key`` must be unique in a run and stable across resumes.  ``meta`` carries
    per-lane values needed by row functions (prompt id, text length, timestep,
    image size, ...).
    """

    key: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Graph:
    rows: list[Row]
    keep: set[str]
    last_use: dict[str, int]
    consumers: dict[str, list[int]]
    producers: dict[str, int]


def build_graph(rows: list[Row], keep: Iterable[str] = ()) -> Graph:
    """Build a graph, indexing producers, consumers, and last uses."""
    keep = set(keep)
    consumers: dict[str, list[int]] = {}
    producers: dict[str, int] = {}
    for index, row in enumerate(rows):
        for name in row.in_states():
            consumers.setdefault(name, []).append(index)
        for name in row.out_states():
            if name in producers:
                raise ValueError(
                    f"state {name!r} produced twice (rows {producers[name]} and {index})"
                )
            producers[name] = index
    last_use: dict[str, int] = {}
    for name, uses in consumers.items():
        last_use[name] = max(uses)
    for name, index in producers.items():
        last_use.setdefault(name, index)
    # initial inputs have no producer
    for row in rows:
        for name in row.in_states():
            if name not in producers:
                last_use.setdefault(name, max(consumers[name]))
    # verify all consumed states have a producer or are initial states
    return Graph(
        rows=rows,
        keep=keep,
        last_use=last_use,
        consumers=consumers,
        producers=producers,
    )


# ---------------------------------------------------------------------------
# Context / stats
# ---------------------------------------------------------------------------


@dataclass
class RowContext:
    row: Row
    lane: Lane
    row_index: int
    branch: str | None = None
    step: int | None = None
    run_id: str | None = None
    stage: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class StageEvent:
    row_id: str
    row_name: str
    lane_key: str
    row_index: int
    stage: str
    t: float
    bytes: int = 0
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunStats:
    rows: int = 0
    lane_rows: int = 0
    stage_seconds: dict[str, float] = field(default_factory=dict)
    weight_bytes: int = 0
    input_bytes: int = 0
    output_bytes: int = 0
    peak_host_bytes: int = 0
    peak_gpu_allocated: int = 0
    peak_gpu_reserved: int = 0
    started: float = field(default_factory=time.perf_counter)
    finished: float | None = None

    def add_stage(self, stage: str, seconds: float) -> None:
        self.stage_seconds[stage] = self.stage_seconds.get(stage, 0.0) + seconds

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "lane_rows": self.lane_rows,
            "stage_seconds": {k: round(v, 6) for k, v in self.stage_seconds.items()},
            "weight_bytes": self.weight_bytes,
            "input_bytes": self.input_bytes,
            "output_bytes": self.output_bytes,
            "peak_host_bytes": self.peak_host_bytes,
            "peak_gpu_allocated": self.peak_gpu_allocated,
            "peak_gpu_reserved": self.peak_gpu_reserved,
            "seconds": round((self.finished or time.perf_counter()) - self.started, 3),
        }


# ---------------------------------------------------------------------------
# Weight store (safetensors, lazy)
# ---------------------------------------------------------------------------


class WeightStore:
    """Lazy safetensors weight reader for a checkpoint."""

    def __init__(
        self, model_dir: str | Path, *, device: str | torch.device = "cuda"
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self._index: dict[str, tuple[Path, str, tuple[int, ...]]] = {}
        self._handles: dict[Path, Any] = {}
        for path in sorted(self.model_dir.rglob("*.safetensors")):
            handle = safe_open(str(path), framework="pt", device="cpu")
            self._handles[path] = handle
            for key in handle.keys():  # noqa: SIM118 - safetensors handle API
                sl = handle.get_slice(key)
                self._index[key] = (path, str(sl.get_dtype()), tuple(sl.get_shape()))
        self.loaded_keys: set[str] = set()

    def keys(self) -> list[str]:
        return list(self._index)

    def has(self, key: str) -> bool:
        return key in self._index

    def shape(self, key: str) -> tuple[int, ...]:
        return self._index[key][2]

    def dtype(self, key: str) -> str:
        return self._index[key][1]

    def raw_tensor(self, key: str) -> torch.Tensor:
        path, _, _ = self._index[key]
        return self._handles[path].get_tensor(key)

    def load_many(
        self, keys: Iterable[str], *, device: str | torch.device | None = None
    ) -> dict[str, torch.Tensor]:
        device = torch.device(device) if device is not None else self.device
        out: dict[str, torch.Tensor] = {}
        for key in keys:
            tensor = self.raw_tensor(key)
            if tensor.device != device:
                tensor = tensor.to(device=device)
            out[key] = tensor
        return out

    def load(
        self, keys: Iterable[str], *, device: str | torch.device | None = None
    ) -> dict[str, torch.Tensor]:
        return self.load_many(keys, device=device)

    def close(self) -> None:
        self._handles.clear()


# ---------------------------------------------------------------------------
# Host state store (the scheduler's "task state" tier)
# ---------------------------------------------------------------------------


@dataclass
class _Stored:
    tensor: torch.Tensor
    nbytes: int
    row_index: int
    row_id: str
    name: str


class HostStateStore:
    """Host-side states between rows.

    States move to the GPU for the memory and execute stages and are released
    after their last consumer. ``on_output`` receives every produced state.
    """

    def __init__(
        self, *, on_output: Callable[[Lane, Row, str, torch.Tensor], None] | None = None
    ) -> None:
        self._states: dict[tuple[str, str], _Stored] = {}
        self.host_bytes = 0
        self.peak_host_bytes = 0
        self.on_output = on_output
        self.evicted = 0

    def put(
        self,
        lane: Lane,
        name: str,
        tensor: torch.Tensor,
        *,
        row: Row,
        row_index: int,
        persist: bool = False,
    ) -> None:
        if not torch.is_tensor(tensor):
            raise TypeError(
                f"row {row.row_id} output {name!r} is not a tensor: {type(tensor)!r}"
            )
        tensor = tensor.detach()
        if tensor.is_cuda:
            cpu = tensor.to("cpu", non_blocking=False)
        else:
            cpu = tensor
        nbytes = cpu.numel() * cpu.element_size()
        key = (lane.key, name)
        old = self._states.get(key)
        if old is not None:
            self.host_bytes -= old.nbytes
            self.evicted += 1
        self._states[key] = _Stored(
            tensor=cpu, nbytes=nbytes, row_index=row_index, row_id=row.row_id, name=name
        )
        self.host_bytes += nbytes
        self.peak_host_bytes = max(self.peak_host_bytes, self.host_bytes)
        if self.on_output is not None:
            self.on_output(lane, row, name, cpu)

    def get(self, lane: Lane, name: str) -> torch.Tensor:
        try:
            return self._states[(lane.key, name)].tensor
        except KeyError:
            live = sorted(k[1] for k in self._states if k[0] == lane.key)
            raise KeyError(
                f"lane {lane.key!r} has no live state {name!r}; live={live}"
            ) from None

    def has(self, lane: Lane, name: str) -> bool:
        return (lane.key, name) in self._states

    def free(self, lane: Lane, name: str) -> int:
        entry = self._states.pop((lane.key, name), None)
        if entry is None:
            return 0
        self.host_bytes -= entry.nbytes
        self.evicted += 1
        return entry.nbytes

    def pop(self, lane: Lane, name: str) -> torch.Tensor:
        entry = self._states.pop((lane.key, name))
        self.host_bytes -= entry.nbytes
        return entry.tensor

    def live_names(self, lane: Lane) -> list[str]:
        return sorted(k[1] for k in self._states if k[0] == lane.key)

    def clear(self) -> None:
        self._states.clear()
        self.host_bytes = 0


# ---------------------------------------------------------------------------
# Generic row runner (host-tier state) for small VAE prefix segments
# ---------------------------------------------------------------------------


class GraphRunner:
    """Execute a graph row-major over lanes through five stages."""

    def __init__(
        self,
        weight_store: WeightStore,
        *,
        device: str | torch.device = "cuda",
        on_stage: Callable[[StageEvent], None] | None = None,
        on_output: Callable[[Lane, Row, str, torch.Tensor], None] | None = None,
        on_row: Callable[[Row, int, int, dict[str, Any]], None] | None = None,
        record_events: bool = False,
        verbose: bool = False,
        log_every: int = 0,
    ) -> None:
        self.weight_store = weight_store
        self.device = torch.device(device)
        self.on_stage = on_stage
        self.on_output = on_output
        self.on_row = on_row
        self.record_events = record_events
        self.events: list[StageEvent] = []
        self.verbose = verbose
        self.log_every = log_every
        self.stats = RunStats()

    # -- the five stages -------------------------------------------------
    def _fetch(self, row: Row, ctx: RowContext) -> dict[str, torch.Tensor]:
        if row.on_fetch is not None:
            row.on_fetch(row, ctx)
        weights = self.weight_store.load_many(row.weights, device=self.device)
        return weights

    def _decode(self, row: Row, ctx: RowContext) -> dict[str, Any]:
        if row.on_decode is not None:
            row.on_decode(row, ctx)
        return dict(row.params)

    def _memory(self, row: Row, ctx: RowContext) -> dict[str, torch.Tensor]:
        inputs: dict[str, torch.Tensor] = {}
        actual_names = list(row.in_states())
        if row.on_memory is not None:
            row.on_memory(row, ctx, actual_names)
        for logical, actual in zip(row.inputs, actual_names):
            t = self._host.get(ctx.lane, actual)
            if t.device != self.device:
                t = t.to(self.device, non_blocking=False)
            inputs[logical] = t
        return inputs

    def _execute(
        self,
        row: Row,
        ctx: RowContext,
        weights: dict[str, torch.Tensor],
        inputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        if row.on_execute is not None:
            row.on_execute(row, ctx)
        out = row.fn(inputs, weights, ctx)
        if not isinstance(out, dict):
            raise TypeError(
                f"row {row.row_id} ({row.name}) must return dict, got {type(out)!r}"
            )
        missing = [name for name in row.outputs if name not in out]
        if missing:
            raise KeyError(f"row {row.row_id} ({row.name}) missing outputs {missing}")
        extra = [name for name in out if name not in row.outputs]
        if extra:
            raise KeyError(
                f"row {row.row_id} ({row.name}) returned undeclared outputs {extra}"
            )
        return out

    def _writeback(
        self, row: Row, ctx: RowContext, outputs: dict[str, torch.Tensor]
    ) -> None:
        actual_names = list(row.out_states())
        if row.on_writeback is not None:
            row.on_writeback(row, ctx, actual_names)
        for logical, actual in zip(row.outputs, actual_names):
            tensor = outputs[logical]
            if not torch.is_tensor(tensor):
                raise TypeError(f"row {row.row_id} output {logical!r} is not a tensor")
            self._host.put(ctx.lane, actual, tensor, row=row, row_index=ctx.row_index)

    # -- driver ----------------------------------------------------------
    def run(
        self,
        graph: Graph,
        lanes: list[Lane],
        initial_states: Mapping[str, Mapping[str, torch.Tensor]],
        *,
        branch: str | None = None,
        step: int | None = None,
        run_id: str | None = None,
        start_row: int = 0,
        seed_states: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
    ) -> tuple[dict[str, dict[str, torch.Tensor]], HostStateStore, RunStats]:
        """Run a graph for lanes.

        ``initial_states`` seeds rows that start at row 0. For ``start_row > 0``,
        ``seed_states`` supplies every state present at that row.
        """
        self._host = HostStateStore(on_output=self.on_output)
        self.stats = RunStats()
        started = time.perf_counter()
        if start_row < 0 or start_row > len(graph.rows):
            raise ValueError(f"invalid start_row {start_row}")
        with torch.inference_mode():
            for lane in lanes:
                for name, tensor in initial_states.get(lane.key, {}).items():
                    self._seed(lane, name, tensor, graph, start_row)
                if seed_states:
                    for name, tensor in seed_states.get(lane.key, {}).items():
                        self._seed(lane, name, tensor, graph, start_row)

            # If some initial state has no consumers and is not kept, release it.
            for lane in lanes:
                for name in list(self._host.live_names(lane)):
                    if (
                        name not in graph.keep
                        and graph.last_use.get(name, -1) < start_row
                    ):
                        self._host.free(lane, name)

            for row_index in range(start_row, len(graph.rows)):
                row = graph.rows[row_index]
                t_row0 = time.perf_counter()
                # ---- FETCH ----
                t0 = time.perf_counter()
                weight_bytes = 0
                for k in row.weights:
                    _, dt, shp = self.weight_store._index[k]
                    weight_bytes += _numel(shp) * _dtype_bytes(dt)
                weights = (
                    self._fetch(
                        row,
                        RowContext(
                            row=row,
                            lane=lanes[0] if lanes else Lane("_"),
                            row_index=row_index,
                            branch=branch,
                            step=step,
                            run_id=run_id,
                            stage="fetch",
                        ),
                    )
                    if lanes
                    else {}
                )
                t1 = time.perf_counter()
                self.stats.add_stage("fetch", t1 - t0)
                self.stats.weight_bytes += weight_bytes
                self._emit(
                    row,
                    lanes[0] if lanes else Lane("_"),
                    row_index,
                    "fetch",
                    t0,
                    t1,
                    weight_bytes,
                    branch,
                    step,
                    run_id,
                    {"keys": list(row.weights)},
                )

                for lane in lanes:
                    ctx = RowContext(
                        row=row,
                        lane=lane,
                        row_index=row_index,
                        branch=branch,
                        step=step,
                        run_id=run_id,
                        stage="decode",
                    )
                    # ---- DECODE ----
                    t0 = time.perf_counter()
                    self._decode(row, ctx)
                    t1 = time.perf_counter()
                    self.stats.add_stage("decode", t1 - t0)
                    self._emit(
                        row,
                        lane,
                        row_index,
                        "decode",
                        t0,
                        t1,
                        0,
                        branch,
                        step,
                        run_id,
                        {},
                    )

                    # ---- MEMORY ----
                    t0 = time.perf_counter()
                    inputs = self._memory(row, ctx)
                    t1 = time.perf_counter()
                    in_bytes = sum(
                        t.numel() * t.element_size() for t in inputs.values()
                    )
                    self.stats.add_stage("memory", t1 - t0)
                    self.stats.input_bytes += in_bytes
                    self._emit(
                        row,
                        lane,
                        row_index,
                        "memory",
                        t0,
                        t1,
                        in_bytes,
                        branch,
                        step,
                        run_id,
                        {"inputs": list(row.in_states())},
                    )

                    # ---- EXECUTE ----
                    t0 = time.perf_counter()
                    try:
                        outputs = self._execute(row, ctx, weights, inputs)
                    except torch.OutOfMemoryError as exc:
                        # One clean retry: drop caches and re-fetch/reload inputs.
                        torch.cuda.empty_cache()
                        del inputs
                        inputs = self._memory(row, ctx)
                        outputs = self._execute(row, ctx, weights, inputs)
                        if self.verbose:
                            print(
                                f"[oom-retry] row {row.row_id} lane {lane.key}: {type(exc).__name__}",
                                flush=True,
                            )
                    t1 = time.perf_counter()
                    out_bytes = sum(
                        t.numel() * t.element_size() for t in outputs.values()
                    )
                    self.stats.add_stage("execute", t1 - t0)
                    self.stats.output_bytes += out_bytes
                    self._emit(
                        row,
                        lane,
                        row_index,
                        "execute",
                        t0,
                        t1,
                        out_bytes,
                        branch,
                        step,
                        run_id,
                        {},
                    )

                    # ---- WRITEBACK ----
                    t0 = time.perf_counter()
                    self._writeback(row, ctx, outputs)
                    t1 = time.perf_counter()
                    self.stats.add_stage("writeback", t1 - t0)
                    self._emit(
                        row,
                        lane,
                        row_index,
                        "writeback",
                        t0,
                        t1,
                        out_bytes,
                        branch,
                        step,
                        run_id,
                        {"outputs": list(row.out_states())},
                    )

                    # ---- release dead states ----
                    for name in set(row.in_states()):
                        if (
                            name not in graph.keep
                            and graph.last_use.get(name, -1) <= row_index
                        ):
                            self._host.free(lane, name)
                    for name in set(row.out_states()):
                        if (
                            name not in graph.keep
                            and graph.last_use.get(name, row_index) <= row_index
                        ):
                            self._host.free(lane, name)

                    self.stats.lane_rows += 1
                self.stats.rows += 1
                del weights
                if self.on_row is not None:
                    self.on_row(
                        row,
                        row_index,
                        len(lanes),
                        {"seconds": time.perf_counter() - t_row0},
                    )
                if (
                    self.verbose
                    and self.log_every
                    and (row_index + 1) % self.log_every == 0
                ):
                    print(
                        f"[{run_id or 'run'} step={step} branch={branch}] row {row_index + 1}/{len(graph.rows)} "
                        f"{row.name} {time.perf_counter() - started:.1f}s host={self._host.host_bytes / 2**30:.2f}GiB",
                        flush=True,
                    )

            outputs: dict[str, dict[str, torch.Tensor]] = {}
            for lane in lanes:
                lane_out: dict[str, torch.Tensor] = {}
                for name in graph.keep:
                    if self._host.has(lane, name):
                        lane_out[name] = self._host.pop(lane, name)
                outputs[lane.key] = lane_out
            self.stats.peak_host_bytes = self._host.peak_host_bytes
            if self.device.type == "cuda" and torch.cuda.is_available():
                self.stats.peak_gpu_allocated = torch.cuda.max_memory_allocated(
                    self.device
                )
                self.stats.peak_gpu_reserved = torch.cuda.max_memory_reserved(
                    self.device
                )
            self.stats.finished = time.perf_counter()
        return outputs, self._host, self.stats

    def _seed(
        self, lane: Lane, name: str, tensor: torch.Tensor, graph: Graph, start_row: int
    ) -> None:
        if not torch.is_tensor(tensor):
            raise TypeError(
                f"initial state {name!r} for lane {lane.key!r} is not a tensor"
            )
        # Initial states bypass the regular put signature (no row yet).
        cpu = tensor.detach().to("cpu") if tensor.is_cuda else tensor.detach()
        nbytes = cpu.numel() * cpu.element_size()
        self._host._states[(lane.key, name)] = _Stored(
            cpu, nbytes, -1, "<initial>", name
        )
        self._host.host_bytes += nbytes
        self._host.peak_host_bytes = max(
            self._host.peak_host_bytes, self._host.host_bytes
        )

    def _emit(
        self,
        row: Row,
        lane: Lane,
        row_index: int,
        stage: str,
        t0: float,
        t1: float,
        nbytes: int,
        branch: str | None,
        step: int | None,
        run_id: str | None,
        info: dict[str, Any],
    ) -> None:
        if self.on_stage is None and not self.record_events:
            return
        event = StageEvent(
            row.row_id, row.name, lane.key, row_index, stage, t1 - t0, nbytes, info
        )
        if self.record_events:
            self.events.append(event)
        if self.on_stage is not None:
            self.on_stage(event)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _numel(shape: tuple[int, ...]) -> int:
    """Return the number of elements in a shape."""
    n = 1
    for dim in shape:
        n *= int(dim)
    return n


def _dtype_bytes(dtype: str) -> int:
    """Return the byte width of a safetensors dtype."""
    dtype = dtype.split(".")[-1].upper()
    if dtype in {"BF16", "F16", "FLOAT16", "BFLOAT16"}:
        return 2
    if dtype in {"F32", "FLOAT32", "FLOAT"}:
        return 4
    if dtype in {"F64", "FLOAT64"}:
        return 8
    if dtype in {"I64", "INT64"}:
        return 8
    if dtype in {"I32", "INT32"}:
        return 4
    if dtype in {"I16", "INT16"}:
        return 2
    if dtype in {"I8", "INT8", "U8", "BOOL"}:
        return 1
    raise ValueError(f"unknown dtype {dtype}")
