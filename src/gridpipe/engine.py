"""GridPipe engine for running MOSS-Image-SFT row graphs."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .progress import Progress
from .task import Task

DEFAULT_MODEL_DIR = Path(os.environ.get("MOSS_IMAGE_DIR", "MOSS-Image-SFT"))


@contextmanager
def _nvtx(name: str) -> Generator[None, None, None]:
    """Push an NVTX range around a block when CUDA is available."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.nvtx.range_pop()


class Engine:
    """Run MOSS tasks through the row-graph executor.

    Snapshots are written per completed denoise step under
    ``state_dir/<uuid>/`` and resumed when the same UUID is reused.
    ``max_new_steps`` limits a run to a number of new steps.
    """

    def __init__(
        self,
        *,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        state_dir: str | Path | None = None,
        images_dir: str | Path | None = None,
        device: str = "cuda",
        resume: bool = True,
        use_nvtx: bool = True,
        verbose: bool = False,
        max_batch_area: int = 16 * 1024 * 1024,
        max_lanes: int = 16,
        snapshot_keep: int = 1,
        progress: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.state_dir = (
            Path(state_dir) if state_dir is not None else Path.cwd() / "tasks"
        )
        self.images_dir = (
            Path(images_dir) if images_dir is not None else Path.cwd() / "images"
        )
        self.device = device
        self.resume = bool(resume)
        self.use_nvtx = bool(use_nvtx)
        self.verbose = bool(verbose)
        self.max_batch_area = int(max_batch_area)
        self.max_lanes = max(1, int(max_lanes))
        self.snapshot_keep = max(1, int(snapshot_keep))
        self.progress = bool(progress)
        self._tasks: dict[str, Task] = {}

    # --------------------------------------------------------------- tasks
    def add_tasks(self, tasks: Iterable[Task]) -> None:
        for task in tasks:
            if not isinstance(task, Task):
                raise TypeError(f"expected Task, got {type(task).__name__}")
            key = str(task.uuid)
            if key in self._tasks:
                raise ValueError(f"duplicate task UUID: {key}")
            self._tasks[key] = task

    @property
    def tasks(self) -> list[Task]:
        return list(self._tasks.values())

    # ------------------------------------------------------------- snapshots
    def _task_meta(self, task: Task) -> dict[str, Any]:
        return {"version": 1, "task": task.to_dict(), "model_dir": str(self.model_dir)}

    def _resume_step(self, task: Task) -> int:
        d = self.state_dir / str(task.uuid)
        meta_path = d / "meta.json"
        if not self.resume or not d.is_dir():
            return 0
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("task") != task.to_dict() or meta.get("model_dir") != str(
                    self.model_dir
                ):
                    if self.verbose:
                        print(
                            f"[resume] {task.uuid} config changed; restarting from step 0",
                            flush=True,
                        )
                    return 0
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                return 0
        steps: list[int] = []
        for p in d.glob("step_*.pt"):
            try:
                steps.append(int(p.stem.split("_", 1)[1]))
            except (IndexError, ValueError):
                pass
        return (max(steps) + 1) if steps else 0

    def _write_meta(self, task: Task) -> None:
        d = self.state_dir / str(task.uuid)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "meta.json.tmp"
        tmp.write_text(
            json.dumps(self._task_meta(task), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(d / "meta.json")

    # --------------------------------------------------------------- runner
    def run_tasks(
        self,
        tasks: Iterable[Task] | None = None,
        *,
        max_new_steps: int | None = None,
        resume: bool | None = None,
        max_batch_area: int | None = None,
    ) -> dict[str, Any]:
        selected = list(self._tasks.values()) if tasks is None else list(tasks)
        if not selected:
            raise ValueError("no tasks: call add_tasks() or pass tasks to run_tasks()")
        ids = [str(t.uuid) for t in selected]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate task UUIDs: {ids}")
        area_cap = (
            self.max_batch_area if max_batch_area is None else int(max_batch_area)
        )
        if area_cap <= 0:
            raise ValueError("max_batch_area must be > 0")
        # A cfg-enabled task uses two lanes (cond and uncond). Batch accounting
        # counts two lanes and twice the task area for these tasks.
        batches: list[list[Task]] = []
        batch: list[Task] = []
        effective_area = 0
        effective_lanes = 0
        lane_cap = 2 * self.max_lanes
        for task in selected:
            task_lanes = 2 if task.cfg_factor != 1.0 else 1
            task_area = task.width * task.height * task_lanes
            if batch and (
                effective_area + task_area > area_cap
                or effective_lanes + task_lanes > lane_cap
            ):
                batches.append(batch)
                batch, effective_area, effective_lanes = [], 0, 0
            batch.append(task)
            effective_area += task_area
            effective_lanes += task_lanes
        if batch:
            batches.append(batch)

        # Count completed and target denoise steps across all batches.
        use_resume = self.resume if resume is None else bool(resume)
        start_steps: dict[str, int] = {}
        target_by_id: dict[str, int] = {}
        for task in selected:
            start = self._resume_step(task) if use_resume else 0
            start_steps[str(task.uuid)] = start
            target_by_id[str(task.uuid)] = (
                task.steps
                if max_new_steps is None
                else min(task.steps, start + max_new_steps)
            )
        target_steps = sum(target_by_id.values())
        progress = Progress(max(1, target_steps), enabled=self.progress)
        progress.set_phase("starting")

        if len(batches) == 1:
            try:
                return self._run_batch(
                    batches[0],
                    max_new_steps=max_new_steps,
                    resume=resume,
                    progress=progress,
                )
            finally:
                progress.finish()

        import time as _time

        started = _time.perf_counter()
        merged: dict[str, Any] = {
            "tasks": len(selected),
            "elapsed_s": 0.0,
            "phase_times_s": {},
            "phase_counts": {},
            "work_dir": str(self.state_dir),
            "images_dir": str(self.images_dir),
            "images": [],
            "pending": [],
        }
        try:
            for index, group in enumerate(batches):
                if self.verbose:
                    print(
                        f"[batch {index + 1}/{len(batches)}] {len(group)} tasks",
                        flush=True,
                    )
                r = self._run_batch(
                    group, max_new_steps=max_new_steps, resume=resume, progress=progress
                )
                for key, value in r["phase_times_s"].items():
                    merged["phase_times_s"][key] = (
                        merged["phase_times_s"].get(key, 0.0) + value
                    )
                for key, value in r["phase_counts"].items():
                    merged["phase_counts"][key] = (
                        merged["phase_counts"].get(key, 0) + value
                    )
                merged["images"].extend(r["images"])
                merged["pending"].extend(r["pending"])
        finally:
            progress.finish()
        merged["images"] = sorted(set(merged["images"]))
        merged["elapsed_s"] = _time.perf_counter() - started
        return merged

    def _run_batch(
        self,
        selected: list[Task],
        *,
        max_new_steps: int | None = None,
        resume: bool | None = None,
        progress: Progress | None = None,
    ) -> dict[str, Any]:
        import torch

        from .runtime import Runtime

        if max_new_steps is not None:
            max_new_steps = int(max_new_steps)
            if max_new_steps < 0:
                raise ValueError("max_new_steps must be >= 0")
        old_resume = self.resume
        if resume is not None:
            self.resume = bool(resume)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)

        torch.set_grad_enabled(False)
        runtime = Runtime(
            state_dir=self.state_dir,
            images_dir=self.images_dir,
            model_dir=self.model_dir,
            device=self.device,
        )
        runtime.snapshot_keep = self.snapshot_keep

        try:
            rts = []
            for ordinal, task in enumerate(selected):
                resume_step = self._resume_step(task)
                rt = runtime.make_task(
                    task.to_spec(ordinal=ordinal), resume_step=resume_step
                )
                rts.append(rt)
            with runtime._lock:
                runtime.tasks = {rt.id: rt for rt in rts}
            for rt in rts:
                runtime.init_task(rt)
            for task in selected:
                self._write_meta(task)

            initial_completed = {rt.id: int(rt.completed_steps) for rt in rts}
            seen_completed: dict[str, int] = {}
            timings: dict[str, float] = {}
            counts: dict[str, int] = {}

            def run_phase(name: str, fn: Callable[[], Any]) -> None:
                if progress is not None:
                    progress.set_phase(name)
                t0 = time.perf_counter()
                if self.use_nvtx:
                    with _nvtx(name):
                        fn()
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                else:
                    fn()
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                timings[name] = timings.get(name, 0.0) + dt
                counts[name] = counts.get(name, 0) + 1
                if self.verbose:
                    print(f"  [{name}] {dt:.3f}s", flush=True)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            started = time.perf_counter()

            while True:
                with runtime._lock:
                    snapshot = list(runtime.tasks.values())
                if not snapshot:
                    break
                errors = [rt for rt in snapshot if rt.action == "error" or rt.error]
                if errors:
                    detail = "; ".join(f"{rt.id}: {rt.error}" for rt in errors)
                    raise RuntimeError(f"table runner failed: {detail}")

                if (
                    max_new_steps is not None
                    and all(
                        rt.completed_steps
                        >= min(
                            rt.steps, initial_completed.get(rt.id, 0) + max_new_steps
                        )
                        for rt in snapshot
                    )
                    and not any(rt.action == "vae" for rt in snapshot)
                ):
                    # A capped run decodes a pending final VAE.
                    break

                did_work = False
                text_tasks = [rt for rt in snapshot if rt.action == "text"]
                if text_tasks:
                    run_phase(
                        "text",
                        lambda text_tasks=text_tasks: runtime.run_text(text_tasks),
                    )
                    did_work = True

                with runtime._lock:
                    snapshot = list(runtime.tasks.values())
                groups: dict[tuple, list[Any]] = {}
                for rt in snapshot:
                    if rt.action in (
                        "both",
                        "cond",
                        "uncond",
                        "slg",
                        "guidance",
                        "vae",
                    ):
                        groups.setdefault(runtime.group_key(rt), []).append(rt)
                order = {
                    "both": 0,
                    "cond": 1,
                    "uncond": 2,
                    "slg": 3,
                    "guidance": 4,
                    "vae": 5,
                }
                for key in sorted(groups, key=lambda k: (order.get(k[0], 9), k[1:])):
                    action = key[0]
                    group_tasks = [rt for rt in groups[key] if rt.action == action]
                    if not group_tasks:
                        continue
                    did_work = True
                    if action == "both":
                        group_tasks.sort(key=lambda rt: (rt.step, rt.ordinal))
                        run_phase(
                            "both",
                            lambda group_tasks=group_tasks: runtime.run_both(
                                group_tasks
                            ),
                        )
                        continue
                    if action in ("cond", "uncond", "slg"):
                        group_tasks.sort(key=lambda rt: (rt.step, rt.ordinal))
                        if action == "cond":
                            skip: tuple[int, ...] = ()
                        elif action == "uncond":
                            skip = (
                                tuple(group_tasks[0].skip_layers)
                                if group_tasks[0].skip_active()
                                else ()
                            )
                        else:
                            skip = tuple(group_tasks[0].slg_layers)
                        graph = runtime.dit_graph(
                            group_tasks[0].width, group_tasks[0].height, skip
                        )
                    elif action == "guidance":
                        rt0 = group_tasks[0]
                        graph = runtime.guidance_graph(
                            rt0.guidance_mode(), rt0.guidance_scale, rt0.slg_factor
                        )
                    elif action == "vae" and (
                        any(max(rt.width, rt.height) >= 1024 for rt in group_tasks)
                        or sum(rt.width * rt.height for rt in group_tasks) > 700_000
                    ):
                        run_phase(
                            "vae",
                            lambda group_tasks=group_tasks: runtime.run_vae_tiled(
                                group_tasks
                            ),
                        )
                        continue
                    else:
                        graph = runtime.vae_graph()
                    run_phase(
                        action,
                        lambda action=action, group_tasks=group_tasks, graph=graph: (
                            runtime.run_branch(action, group_tasks, graph)
                        ),
                    )

                if progress is not None:
                    with runtime._lock:
                        for rt in runtime.tasks.values():
                            before = seen_completed.get(rt.id, 0)
                            if rt.completed_steps > before:
                                progress.update(
                                    rt.completed_steps - before, phase=progress.phase
                                )
                                seen_completed[rt.id] = rt.completed_steps

                if not did_work:
                    with runtime._lock:
                        remaining = [
                            rt
                            for rt in runtime.tasks.values()
                            if rt.action not in ("done", "error")
                        ]
                    if not remaining:
                        break
                    time.sleep(0.01)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started

            with runtime._lock:
                failed = [
                    rt
                    for rt in runtime.tasks.values()
                    if rt.error or rt.action == "error"
                ]
                pending = [
                    rt.id
                    for rt in runtime.tasks.values()
                    if rt.action not in ("done", "error")
                ]
            if failed:
                raise RuntimeError("; ".join(f"{rt.id}: {rt.error}" for rt in failed))

            images = sorted(str(p) for p in self.images_dir.glob("*.png"))
            return {
                "tasks": len(selected),
                "elapsed_s": elapsed,
                "phase_times_s": dict(timings),
                "phase_counts": dict(counts),
                "work_dir": str(self.state_dir),
                "images_dir": str(self.images_dir),
                "images": images,
                "pending": pending,
            }
        finally:
            self.resume = old_resume
