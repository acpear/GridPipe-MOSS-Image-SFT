"""Row-major GPU execution for GridPipe row graphs.

Rows execute in order, so each row's weights are loaded once and shared by
active lanes. Weight prefetch uses a separate CUDA stream; lane execution stays
on one stream. GPU states move to host when the dynamic VRAM capacity is
exceeded.
"""

from __future__ import annotations

import os
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from .graph import Graph, Lane, Row, RowContext, WeightStore
from .vram import cached_bytes, free_bytes, margin_bytes, state_capacity_bytes

_DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


@dataclass
class LaneJob:
    """One active column in a row-graph execution."""

    key: str
    task_id: str
    role: str | None
    meta: dict[str, Any]
    initial_states: dict[str, torch.Tensor]
    skip_layers: tuple[int, ...] = ()
    status: str = "active"  # active | done | error
    outputs: dict[str, torch.Tensor] | None = None
    error: str | None = None
    error_row: int | None = None
    last_row: int = -1


ErrorHandler = Callable[[LaneJob, int, Row | None], None]


def _row_weight_bytes(weight_store: WeightStore, row: Row) -> int:
    """Return the safetensors byte size of ``row``'s weights."""
    total = 0
    for key in row.weights:
        info = weight_store._index.get(key)
        if info is None:
            continue
        _, dtype, shape = info
        numel = 1
        for dim in shape:
            numel *= int(dim)
        total += numel * _DTYPE_BYTES.get(str(dtype).upper(), 2)
    return total


class WeightPrefetcher:
    """Background loader for row weights on a private CUDA stream.

    Requests are queued in row order. The worker reads weights from safetensors
    and copies them on its own CUDA stream while the current row runs. Discarding
    a prefetch frees VRAM; later rows can request the same weights again.
    """

    def __init__(self, weight_store: WeightStore, device: torch.device) -> None:
        self.store = weight_store
        self.device = device
        self._q: queue.Queue[tuple[int, tuple[str, ...], int] | None] = queue.Queue()
        self._cv = threading.Condition(threading.Lock())
        self._pending: set[int] = set()
        self._results: dict[int, dict[str, torch.Tensor]] = {}
        self._errors: dict[int, BaseException] = {}
        self._taken: set[int] = set()
        self._bytes: dict[int, int] = {}
        self._stop = threading.Event()
        self._stream: torch.cuda.Stream | None = None
        if device.type == "cuda":
            try:
                self._stream = torch.cuda.Stream(device=device)
            except Exception:  # noqa: BLE001 - no CUDA stream means synchronous prefetch
                self._stream = None
        self._thread = threading.Thread(
            target=self._loop, name="weight-prefetch", daemon=True
        )
        self._thread.start()

    def request(self, row_index: int, row: Row, nbytes: int = 0) -> None:
        """Queue one row for prefetching if it is not already queued/ready."""
        with self._cv:
            if (
                row_index in self._pending
                or row_index in self._results
                or row_index in self._errors
                or row_index in self._taken
            ):
                return
            self._pending.add(row_index)
            self._bytes[row_index] = int(nbytes)
        self._q.put((row_index, tuple(row.weights), int(nbytes)))

    def has(self, row_index: int) -> bool:
        """Whether a row is pending, ready, or failed."""
        with self._cv:
            return (
                row_index in self._pending
                or row_index in self._results
                or row_index in self._errors
            )

    def is_ready(self, row_index: int) -> bool:
        """Whether a prefetched row finished its H2D copy."""
        with self._cv:
            return row_index in self._results

    def bytes_for(self, row_index: int) -> int:
        """Estimated bytes owned by a prefetch request."""
        with self._cv:
            return int(self._bytes.get(row_index, 0))

    def outstanding_bytes(self) -> int:
        """Bytes reserved by all pending/ready prefetches."""
        with self._cv:
            return sum(self._bytes.values())

    def pending_or_ready(self) -> list[int]:
        """Pending, ready, or failed row indices."""
        with self._cv:
            return sorted(set(self._pending) | set(self._results) | set(self._errors))

    def wait_ready(self, row_index: int, timeout: float = 90.0) -> None:
        """Block until one prefetched row is ready or has failed."""
        with self._cv:
            ok = self._cv.wait_for(
                lambda: row_index in self._results or row_index in self._errors,
                timeout=timeout,
            )
            if not ok:
                raise TimeoutError(f"weight prefetch timed out for row {row_index}")
            err = self._errors.get(row_index)
            if err is not None:
                raise RuntimeError(f"weight prefetch failed for row {row_index}: {err}")

    def take(self, row_index: int, row: Row) -> dict[str, torch.Tensor]:
        """Return the row's GPU weights, waiting for its prefetch if needed."""
        self.request(row_index, row)
        self.wait_ready(row_index)
        with self._cv:
            self._pending.discard(row_index)
            self._taken.add(row_index)
            self._bytes.pop(row_index, None)
            return self._results.pop(row_index)

    def discard(self, row_index: int) -> None:
        """Drop a prefetched row without copying it back to host."""
        with self._cv:
            self._pending.discard(row_index)
            self._errors.pop(row_index, None)
            self._results.pop(row_index, None)
            self._bytes.pop(row_index, None)

    def _loop(self) -> None:
        while not self._stop.is_set():
            item = self._q.get()
            if item is None or self._stop.is_set():
                break
            row_index, keys, _nbytes = item
            with self._cv:
                if row_index not in self._pending:
                    continue
            try:
                if not keys:
                    weights: dict[str, torch.Tensor] = {}
                elif self._stream is not None:
                    with torch.cuda.stream(self._stream):
                        weights = self.store.load_many(keys, device=self.device)
                    event = torch.cuda.Event()
                    event.record(self._stream)
                    event.synchronize()
                else:
                    weights = self.store.load_many(keys, device=self.device)
                with self._cv:
                    if row_index in self._pending:
                        self._pending.discard(row_index)
                        self._results[row_index] = weights
                        self._cv.notify_all()
            except BaseException as exc:  # noqa: BLE001 - surface worker failures
                # Record prefetch failures for the waiting compute thread.
                with self._cv:
                    if row_index in self._pending:
                        self._pending.discard(row_index)
                        self._errors[row_index] = exc
                        self._cv.notify_all()

    def stop(self) -> None:
        """Stop the prefetch thread and join it."""
        self._stop.set()
        self._q.put(None)
        self._thread.join(timeout=8.0)


def _prefetch_settings() -> tuple[int, int, int]:
    """Return (row cap, weight budget bytes, free-VRAM reserve bytes)."""
    rows = int(os.environ.get("GRIDPIPE_PREFETCH_ROWS", "16"))
    weight_mb = float(os.environ.get("GRIDPIPE_PREFETCH_MB", "512"))
    reserve_mb = float(
        os.environ.get("GRIDPIPE_RESERVE_MB", str(margin_bytes() / (1024 * 1024)))
    )
    return rows, int(weight_mb * 1024 * 1024), int(reserve_mb * 1024 * 1024)


def _is_oom(exc: BaseException) -> bool:
    """Recognize PyTorch CUDA OOM without depending on the exception class."""
    return "out of memory" in str(exc).lower()


def _row_layer(row_id: str) -> int | None:
    """Return the transformer layer number encoded in a row id, if any."""
    if not row_id.startswith("L"):
        return None
    head, sep, _ = row_id.partition(".")
    if not sep or not head[1:].isdigit():
        return None
    return int(head[1:])


def run_graph(
    graph: Graph,
    lanes: list[LaneJob],
    weight_store: WeightStore,
    device: torch.device,
    *,
    on_error: ErrorHandler | None = None,
) -> None:
    """Execute one row graph over ``lanes``.

    Weights are shared and prefetched in row order. GPU states stay resident
    until their last use and move to host when the dynamic capacity is exceeded.
    A lane failure is isolated and passed to ``on_error``.
    """
    if not lanes:
        return
    num_rows = len(graph.rows)
    last_use = graph.last_use
    keep = set(graph.keep)
    # A lane that skips a transformer layer omits its rows. At the layer's
    # output row, alias its output state to the layer's input state.
    row_layers: list[int | None] = []
    layer_inputs: dict[int, str] = {}
    layer_outputs: dict[int, tuple[int, str]] = {}
    for index, row in enumerate(graph.rows):
        layer = _row_layer(row.row_id)
        row_layers.append(layer)
        if layer is None:
            continue
        # L{layer}.norm1's external input is the x stream; modulation and other
        # external inputs are not part of the pass-through state.
        if row.row_id == f"L{layer}.norm1" and layer not in layer_inputs:
            inputs = row.in_states()
            if inputs:
                layer_inputs[layer] = inputs[0]
        for name in row.out_states():
            if name == f"L{layer}.out":
                layer_outputs[layer] = (index, name)
    is_cuda = device.type == "cuda"
    prefetch_rows, prefetch_weight_budget, prefetch_reserve = _prefetch_settings()

    states: dict[str, dict[str, torch.Tensor]] = {}
    for lane in lanes:
        states[lane.key] = {
            name: tensor.detach() for name, tensor in lane.initial_states.items()
        }

    def gpu_state_bytes(state: dict[str, torch.Tensor]) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in state.values()
            if t.device.type == "cuda"
        )

    def total_gpu_state_bytes() -> int:
        return sum(gpu_state_bytes(s) for s in states.values())

    def spill_states(protect: set[tuple[str, str]], target: int) -> None:
        """Offload furthest-future GPU states until total bytes are under target."""
        total = total_gpu_state_bytes()
        if total <= target:
            return
        if os.environ.get("GRIDPIPE_VRAM_DEBUG") == "1":
            print(
                f"[vram] state spill {total - target} bytes (total={total}, target={target})",
                flush=True,
            )
        candidates: list[tuple[int, int, str, str]] = []
        for lane_key, state in states.items():
            for name, tensor in state.items():
                if tensor.device.type == "cuda" and (lane_key, name) not in protect:
                    candidates.append(
                        (
                            last_use.get(name, num_rows),
                            tensor.numel() * tensor.element_size(),
                            lane_key,
                            name,
                        )
                    )
        candidates.sort(key=lambda item: (-item[0], -item[1]))
        for _last, nbytes, lane_key, name in candidates:
            if total <= target:
                break
            tensor = states[lane_key].get(name)
            if tensor is None or tensor.device.type != "cuda":
                continue
            states[lane_key][name] = tensor.to("cpu")
            total -= nbytes

    def fail(lane: LaneJob, row_index: int, row: Row | None, message: str) -> None:
        """Mark one lane failed and notify the scheduler."""
        lane.status = "error"
        lane.error = message
        lane.error_row = row_index
        if on_error is not None:
            on_error(lane, row_index, row)

    prefetcher = WeightPrefetcher(weight_store, device)
    try:
        with torch.inference_mode():
            for row_index in range(num_rows):
                row = graph.rows[row_index]
                active = [lane for lane in lanes if lane.status == "active"]
                row_layer = row_layers[row_index]
                if row_layer is not None:
                    skipped = [lane for lane in active if row_layer in lane.skip_layers]
                    output = layer_outputs.get(row_layer)
                    if skipped and output is not None and output[0] == row_index:
                        input_name = layer_inputs.get(row_layer)
                        out_name = output[1]
                        for lane in skipped:
                            state = states[lane.key]
                            if input_name is None or input_name not in state:
                                fail(
                                    lane,
                                    row_index,
                                    row,
                                    f"cannot pass through skipped layer {row_layer}: missing {input_name!r}",
                                )
                                continue
                            state[out_name] = state[input_name]
                            for name in list(state):
                                if (
                                    name not in keep
                                    and last_use.get(name, -1) <= row_index
                                ):
                                    state.pop(name, None)
                    active = [
                        lane for lane in active if row_layer not in lane.skip_layers
                    ]
                if not active:
                    continue
                weights = prefetcher.take(row_index, row)
                if is_cuda and weights:
                    compute_stream = torch.cuda.current_stream()
                    for tensor in weights.values():
                        if torch.is_tensor(tensor) and tensor.is_cuda:
                            tensor.record_stream(compute_stream)

                outstanding = prefetcher.outstanding_bytes()
                prefetch_free_now: int | None = None
                for future in range(
                    row_index + 1, min(num_rows, row_index + prefetch_rows + 1)
                ):
                    if prefetcher.has(future):
                        continue
                    future_row = graph.rows[future]
                    weight_bytes = _row_weight_bytes(weight_store, future_row)
                    if weight_bytes > 0:
                        if outstanding + weight_bytes > prefetch_weight_budget:
                            break
                        if is_cuda:
                            if prefetch_free_now is None:
                                try:
                                    prefetch_free_now = (
                                        free_bytes(device) + cached_bytes()
                                    )
                                except Exception:  # noqa: BLE001 - best-effort free-VRAM probe
                                    prefetch_free_now = 0
                            if (
                                prefetch_free_now - prefetch_reserve - outstanding
                                < weight_bytes
                            ):
                                break
                    prefetcher.request(future, future_row, weight_bytes)
                    outstanding += weight_bytes

                def drop_prefetched(
                    target_bytes: int = 0, current_row: int = row_index
                ) -> int:
                    """Discard furthest prefetched rows, freeing their VRAM."""
                    freed = 0
                    while True:
                        candidates = [
                            j for j in prefetcher.pending_or_ready() if j > current_row
                        ]
                        if not candidates:
                            break
                        victim = max(candidates)
                        freed += prefetcher.bytes_for(victim)
                        prefetcher.discard(victim)
                        if target_bytes and freed >= target_bytes:
                            break
                    return freed

                # Drop prefetches when outputs need more free VRAM.
                if is_cuda and prefetcher.outstanding_bytes() > 0:
                    estimate = 64 * 1024 * 1024
                    for lane in active:
                        state = states[lane.key]
                        input_bytes = sum(
                            state[name].numel() * state[name].element_size()
                            for name in row.in_states()
                            if name in state
                        )
                        estimate = max(estimate, 2 * input_bytes)
                    try:
                        free_now = free_bytes(device) + cached_bytes()
                    except Exception:  # noqa: BLE001 - best-effort free-VRAM probe
                        free_now = prefetch_reserve
                    if free_now < prefetch_reserve + estimate:
                        drop_prefetched(max(0, prefetch_reserve + estimate - free_now))

                # free+cached+state remains constant as states grow, so one
                # capacity sample is valid for every lane in the row.
                row_capacity = (
                    state_capacity_bytes(device, total_gpu_state_bytes())
                    if is_cuda
                    else 1 << 60
                )

                for lane in active:
                    state = states[lane.key]
                    missing = [name for name in row.in_states() if name not in state]
                    if missing:
                        fail(
                            lane,
                            row_index,
                            row,
                            f"missing state(s) {missing} for row {row.row_id!r}",
                        )
                        continue
                    required = sum(
                        state[name].numel() * state[name].element_size()
                        for name in row.in_states()
                        if state[name].device.type != "cuda"
                    )
                    protect = {(lane.key, name) for name in row.in_states()}
                    if required and total_gpu_state_bytes() + required > row_capacity:
                        spill_states(protect, max(0, row_capacity - required))
                    for name in row.in_states():
                        tensor = state[name]
                        if tensor.device.type != "cuda" and is_cuda:
                            state[name] = tensor.to(device)

                    row_ctx = RowContext(
                        row=row,
                        lane=Lane(lane.key, lane.meta),
                        row_index=row_index,
                        branch=lane.meta.get("branch"),
                        step=lane.meta.get("step"),
                        run_id=lane.meta.get("run_id"),
                        stage="execute",
                    )
                    inputs: dict[str, torch.Tensor] = {}
                    outputs: dict[str, torch.Tensor] | None = None
                    try:
                        for logical, actual in zip(row.inputs, list(row.in_states())):
                            tensor = state[actual]
                            if is_cuda and tensor.device.type != "cuda":
                                tensor = tensor.to(device)
                                state[actual] = tensor
                            inputs[logical] = tensor
                        try:
                            outputs = row.fn(inputs, weights, row_ctx)
                        except Exception as oom_exc:
                            if not _is_oom(oom_exc):
                                raise
                            drop_prefetched(256 * 1024 * 1024)
                            if is_cuda:
                                torch.cuda.empty_cache()
                            outputs = row.fn(inputs, weights, row_ctx)
                            del oom_exc
                    except Exception as exc:  # noqa: BLE001 - isolate per-lane row failures
                        fail(lane, row_index, row, f"{type(exc).__name__}: {exc}")
                        continue
                    finally:
                        del inputs
                    if outputs is None:
                        fail(lane, row_index, row, "row returned no outputs")
                        continue
                    try:
                        if not isinstance(outputs, dict):
                            raise TypeError(
                                f"row {row.row_id} returned {type(outputs)!r}, expected dict"
                            )
                        missing_out = [
                            name for name in row.outputs if name not in outputs
                        ]
                        if missing_out:
                            raise KeyError(
                                f"row {row.row_id} missing outputs {missing_out}"
                            )
                        for logical, actual in zip(row.outputs, list(row.out_states())):
                            tensor = outputs[logical]
                            if not torch.is_tensor(tensor):
                                raise TypeError(
                                    f"row {row.row_id} output {logical!r} is not a tensor"
                                )
                            state[actual] = tensor.detach()
                    except Exception as exc:  # noqa: BLE001 - validate row outputs as one unit
                        fail(lane, row_index, row, f"{type(exc).__name__}: {exc}")
                        continue
                    finally:
                        del outputs

                    for name in set(row.in_states()):
                        if name not in keep and last_use.get(name, -1) <= row_index:
                            state.pop(name, None)
                    for name in set(row.out_states()):
                        if (
                            name not in keep
                            and last_use.get(name, row_index) <= row_index
                        ):
                            state.pop(name, None)
                    lane.last_row = row_index

                    if total_gpu_state_bytes() > row_capacity:
                        protect_next = {
                            (lane_key, name)
                            for lane_key, s in states.items()
                            for name, tensor in s.items()
                            if tensor.device.type == "cuda"
                            and last_use.get(name, num_rows) <= row_index + 1
                        }
                        spill_states(protect_next, row_capacity)
                        if total_gpu_state_bytes() > row_capacity:
                            spill_states(set(), row_capacity)

                # Drop prefetches when outputs lower free VRAM below the reserve.
                if is_cuda and prefetcher.outstanding_bytes() > 0:
                    try:
                        free_now = free_bytes(device) + cached_bytes()
                    except Exception:  # noqa: BLE001 - best-effort free-VRAM probe
                        free_now = prefetch_reserve
                    if free_now < prefetch_reserve:
                        drop_prefetched(prefetch_reserve - free_now)
                del weights

            for lane in lanes:
                if lane.status != "active":
                    continue
                state = states[lane.key]
                missing = [name for name in keep if name not in state]
                if missing:
                    fail(
                        lane,
                        num_rows - 1,
                        graph.rows[-1] if graph.rows else None,
                        f"graph finished without keep states {missing}",
                    )
                    continue
                lane.outputs = {name: state[name] for name in keep}
                lane.status = "done"
    finally:
        prefetcher.stop()
