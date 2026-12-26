"""Runtime for one GridPipe batch: models, prompts, task state, and VAE dispatch."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from . import dit as dit_component
from . import guidance as guidance_component
from . import text as text_component
from . import vae as vae_component
from .executor import LaneJob, run_graph
from .graph import Graph, Lane, Row, WeightStore
from .prompting import load_tokenizer, tokenize_prompt
from .scheduler import make_timesteps

LOG = logging.getLogger(__name__)
DEFAULT_DEVICE = "cuda"


@dataclass
class TaskRuntime:
    id: str
    prompt: str
    negative_prompt: str
    width: int
    height: int
    steps: int
    guidance_scale: float
    shift: float
    seed: int
    skip_layers: tuple[int, ...]
    max_sequence_length: int
    ordinal: int = 0
    slg_factor: float = 0.0
    slg_layers: tuple[int, ...] = ()
    slg_start: float = 0.0
    slg_stop: float = 1.0

    action: str = "text"  # text | cond | uncond | slg | guidance | vae | done | error
    step: int = 0  # current denoise step index (also completed when idle)
    completed_steps: int = 0
    resume_step: int = 0
    text_done: bool = False
    prompt_states: dict[str, dict[str, Any]] = field(default_factory=dict)
    prompt_tokens: dict[str, dict[str, Any]] = field(default_factory=dict)
    current_latent: torch.Tensor | None = None
    cond_pred: torch.Tensor | None = None
    uncond_pred: torch.Tensor | None = None
    slg_pred: torch.Tensor | None = None
    timesteps: torch.Tensor | None = None
    sigmas: torch.Tensor | None = None
    error: str | None = None
    error_row: int | None = None
    error_phase: str | None = None
    error_step: int | None = None
    initialized: bool = False

    def ensure_timesteps(self) -> None:
        if self.timesteps is None or self.sigmas is None:
            self.timesteps, self.sigmas = make_timesteps(self.steps, shift=self.shift)

    def skip_active(self) -> bool:
        """Whether uncond/SLG skipping is active for the current denoise step."""
        n = len(self.timesteps) if self.timesteps is not None else self.steps
        return self.slg_start <= (self.step / max(1, n)) < self.slg_stop

    def slg_active(self) -> bool:
        return self.slg_factor > 0.0 and bool(self.slg_layers) and self.skip_active()

    def cfg_enabled(self) -> bool:
        return float(self.guidance_scale) != 1.0

    def guidance_mode(self) -> str:
        cfg = self.cfg_enabled()
        slg = self.slg_active()
        if cfg and slg:
            return "cfg_slg"
        if cfg:
            return "cfg"
        if slg:
            return "slg"
        return "cond"


# ---------------------------------------------------------------------------
# Runtime: models, graphs, task bookkeeping and persistence
# ---------------------------------------------------------------------------
class Runtime:
    """Own one batch's models, graphs, prompt cache and task states."""

    def __init__(
        self,
        *,
        state_dir: Path,
        images_dir: Path,
        model_dir: Path,
        device: str = DEFAULT_DEVICE,
    ) -> None:
        self.state_dir = state_dir
        self.images_dir = images_dir
        self.model_dir = model_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)

        self.device = torch.device(device)
        self.snapshot_keep = 1
        self._prompt_cache_model_tag: str | None = None
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is required for the MOSS executor but is unavailable"
            )

        self.tasks: dict[str, TaskRuntime] = {}
        self._lock = threading.RLock()
        torch.backends.cuda.matmul.allow_tf32 = True
        self.tokenizer = load_tokenizer(model_dir / "tokenizer")
        self.weight_store = WeightStore(model_dir, device=self.device)
        self.text_cfg = None
        self.graph_cache: dict[tuple, Graph] = {}
        self.text_graph: Graph | None = None

    # ------------------------------------------------------------- control
    def make_task(self, spec: dict[str, Any], *, resume_step: int = 0) -> TaskRuntime:
        return TaskRuntime(
            id=str(spec["id"]),
            prompt=str(spec.get("prompt", "")),
            negative_prompt=str(spec.get("negative_prompt", "")),
            width=int(spec["width"]),
            height=int(spec["height"]),
            steps=int(spec["steps"]),
            guidance_scale=float(spec.get("guidance_scale", 3.0)),
            shift=float(spec.get("shift", 5.0)),
            seed=int(spec.get("seed", 0)),
            skip_layers=tuple(
                sorted(int(x) for x in spec.get("uncond_skip_layers", [22]))
            ),
            max_sequence_length=int(spec.get("max_sequence_length", 4096)),
            ordinal=int(spec.get("ordinal", 0)),
            slg_factor=float(spec.get("slg_factor", spec.get("slg_scale", 0.0))),
            slg_layers=tuple(sorted(int(x) for x in (spec.get("slg_layers") or ()))),
            slg_start=float(spec.get("slg_start", 0.0)),
            slg_stop=float(spec.get("slg_stop", 1.0)),
            resume_step=int(resume_step),
        )

    # ------------------------------------------------------------- paths/io
    def _task_dir(self, tid: str) -> Path:
        return self.state_dir / tid

    def _save_prompt_file(self, rt: TaskRuntime) -> None:
        if not all(role in rt.prompt_states for role in ("positive", "negative")):
            return
        d = self._task_dir(rt.id)
        d.mkdir(parents=True, exist_ok=True)
        data = {}
        for role in ("positive", "negative"):
            st = rt.prompt_states[role]
            data[f"{role}__hidden"] = st["hidden"].cpu()
            data[f"{role}__text_length"] = torch.tensor(
                [int(st["text_length"])], dtype=torch.int64
            )
        tmp = d / "prompts.pt.tmp"
        torch.save(data, tmp)
        os.replace(tmp, d / "prompts.pt")

    def _load_prompt_file(self, rt: TaskRuntime) -> bool:
        path = self._task_dir(rt.id) / "prompts.pt"
        if not path.is_file():
            return False
        try:
            data = torch.load(path, map_location="cpu", weights_only=True)
            for role in ("positive", "negative"):
                hidden = data[f"{role}__hidden"]
                text_len = int(data[f"{role}__text_length"].item())
                rt.prompt_states[role] = {"hidden": hidden, "text_length": text_len}
            return True
        except Exception as exc:  # noqa: BLE001 - corrupt cache is regenerated
            LOG.warning(f"failed loading prompts for {rt.id}: {exc}")
            return False

    def _save_latent(self, rt: TaskRuntime, step: int) -> None:
        if rt.current_latent is None:
            return
        d = self._task_dir(rt.id)
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"step_{step:04d}.pt"
        tmp = d / f"step_{step:04d}.pt.tmp"
        torch.save(rt.current_latent.detach().cpu().float(), tmp)
        os.replace(tmp, path)
        # Keep at most snapshot_keep recent latent snapshots.
        keep = max(1, int(getattr(self, "snapshot_keep", 1)))
        for old in d.glob("step_*.pt"):
            try:
                old_step = int(old.stem.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            if old_step < step - keep + 1:
                old.unlink(missing_ok=True)

    def _load_latent(self, rt: TaskRuntime, step: int) -> bool:
        path = self._task_dir(rt.id) / f"step_{step:04d}.pt"
        if not path.is_file():
            return False
        try:
            rt.current_latent = torch.load(
                path, map_location="cpu", weights_only=True
            ).float()
            return True
        except Exception as exc:  # noqa: BLE001 - corrupt snapshot restarts the step
            LOG.warning(f"failed loading latent {rt.id} step {step}: {exc}")
            return False

    def _drop_task_files(self, rt: TaskRuntime) -> None:
        d = self._task_dir(rt.id)
        if d.is_dir():
            try:
                for p in d.iterdir():
                    if p.is_file():
                        p.unlink()
                d.rmdir()
            except OSError:
                pass
        img = self.images_dir / f"{rt.id}.png"
        try:
            if img.exists():
                img.unlink()
        except OSError:
            pass

    # ------------------------------------------------------------- graphs
    def _text_graph(self) -> Graph:
        if self.text_graph is None:
            from transformers import AutoConfig

            if self.text_cfg is None:
                self.text_cfg = AutoConfig.from_pretrained(
                    str(self.model_dir / "text_encoder"), local_files_only=True
                )
            self.text_graph = text_component.build_text_rows(self.text_cfg)
        return self.text_graph

    def dit_graph(self, width: int, height: int, skip: tuple[int, ...]) -> Graph:
        key = ("dit", width, height, skip)
        g = self.graph_cache.get(key)
        if g is None:
            cfg = dit_component.DitConfig(height=height, width=width)
            g = dit_component.build_dit_rows(cfg, skip_layers=skip)
            self.graph_cache[key] = g
        return g

    def guidance_graph(
        self, mode: str, guidance_scale: float, slg_scale: float = 0.0
    ) -> Graph:
        key = (
            "guidance",
            str(mode),
            round(float(guidance_scale), 6),
            round(float(slg_scale), 6),
        )
        g = self.graph_cache.get(key)
        if g is None:
            g = guidance_component.build_guidance_rows(
                guidance_scale=guidance_scale, slg_scale=slg_scale, mode=mode
            )
            self.graph_cache[key] = g
        return g

    def vae_graph(self) -> Graph:
        key = ("vae",)
        g = self.graph_cache.get(key)
        if g is None:
            g = vae_component.build_vae_decode_graph()
            self.graph_cache[key] = g
        return g

    # ------------------------------------------------------------- init/resume
    def init_task(self, rt: TaskRuntime) -> None:
        if rt.initialized:
            return
        rt.initialized = True
        rt.ensure_timesteps()
        resume = max(0, min(int(rt.resume_step), rt.steps))
        rt.resume_step = resume
        if resume > 0:
            prompt_loaded = self._load_prompt_file(rt)
            latent_loaded = self._load_latent(
                rt, rt.steps - 1 if resume >= rt.steps else resume - 1
            )
            if not latent_loaded:
                LOG.warning(
                    f"resume snapshot missing for {rt.id}; restarting from step 0"
                )
                resume = 0
                rt.resume_step = 0
                rt.prompt_states.clear()
                rt.text_done = False
                prompt_loaded = False
            else:
                rt.step = resume
                rt.completed_steps = resume
                rt.text_done = True
                if resume >= rt.steps:
                    rt.action = "vae"
                else:
                    rt.action = "both" if rt.cfg_enabled() else "cond"
                if prompt_loaded:
                    LOG.warning(
                        f"resumed {rt.id} at step {resume}/{rt.steps} from saved prompts+latent"
                    )
                    return
                # Prompts missing: re-encode text first, then jump to the resumed step.
                rt.action = "text"
                rt.text_done = False
                LOG.warning(
                    f"resumed {rt.id} at step {resume}/{rt.steps}; prompts missing, re-encoding"
                )
                return
        rt.step = 0
        rt.completed_steps = 0
        rt.action = "text"
        rt.text_done = False
        rt.current_latent = None
        self._drop_task_files(rt)

    # ------------------------------------------------------------- scheduler helpers
    def _on_lane_error(
        self, lane: LaneJob, row_index: int, row_obj: Row | None = None
    ) -> None:
        """Mark the task attached to a failed lane as failed."""
        rt = self.tasks.get(lane.task_id)
        if rt is None:
            return
        rt.error = lane.error or "execution failed"
        rt.error_row = int(row_index)
        rt.error_phase = lane.meta.get("phase") or lane.meta.get("branch")
        rt.error_step = lane.meta.get("step")
        rt.action = "error"

    def _prompt_model_tag(self) -> str:
        if self._prompt_cache_model_tag is None:
            digest = hashlib.sha256()
            for rel in ("text_encoder", "tokenizer"):
                root = self.model_dir / rel
                if not root.exists():
                    continue
                for path in sorted(root.rglob("*")):
                    if not path.is_file():
                        continue
                    st = path.stat()
                    digest.update(
                        f"{rel}/{path.relative_to(root)}:{st.st_size}:{st.st_mtime_ns}".encode()
                    )
            self._prompt_cache_model_tag = digest.hexdigest()
        return self._prompt_cache_model_tag

    def _prompt_cache_file(self, text: str, max_sequence_length: int) -> Path:
        payload = f"v1\0{self.model_dir}\0{self._prompt_model_tag()}\0{int(max_sequence_length)}\0{text}"
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:40]
        return self.state_dir / "_prompt_cache" / f"{digest}.pt"

    def _load_prompt_cache(
        self, text: str, max_sequence_length: int
    ) -> dict[str, Any] | None:
        path = self._prompt_cache_file(text, max_sequence_length)
        if not path.is_file():
            return None
        try:
            data = torch.load(path, map_location="cpu", weights_only=True)
            hidden = data["hidden"]
            return {"hidden": hidden, "text_length": int(data["text_length"])}
        except Exception:  # noqa: BLE001 - corrupt prompt cache is recomputed
            return None

    def _save_prompt_cache(
        self,
        text: str,
        max_sequence_length: int,
        hidden: torch.Tensor,
        text_length: int,
    ) -> None:
        path = self._prompt_cache_file(text, max_sequence_length)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "hidden": hidden.detach().cpu().contiguous(),
                    "text_length": int(text_length),
                },
                tmp,
            )
            os.replace(tmp, path)
        except Exception:  # noqa: BLE001 - prompt cache is best-effort
            # Prompt-cache writes are best-effort.
            LOG.debug("prompt cache write failed for %s", path)

    def _build_text_lanes(
        self, tasks: list[TaskRuntime]
    ) -> tuple[list[LaneJob], dict[str, list[tuple[TaskRuntime, str]]]]:
        """Create one text lane per unique prompt and sequence length."""
        lanes: list[LaneJob] = []
        members: dict[str, list[tuple[TaskRuntime, str]]] = {}
        unique: dict[tuple[str, int], str] = {}
        for rt in tasks:
            for role, text in (
                ("positive", rt.prompt),
                ("negative", rt.negative_prompt),
            ):
                if role in rt.prompt_states:
                    continue
                key = (text, rt.max_sequence_length)
                lane_key = unique.get(key)
                if lane_key is None:
                    if role not in rt.prompt_tokens:
                        rt.prompt_tokens[role] = tokenize_prompt(
                            self.tokenizer,
                            text,
                            max_sequence_length=rt.max_sequence_length,
                        )
                    tok = rt.prompt_tokens[role]
                    lane_key = f"text{len(lanes)}"
                    unique[key] = lane_key
                    lanes.append(
                        LaneJob(
                            key=lane_key,
                            task_id=rt.id,
                            role=role,
                            meta={
                                "text_length": int(tok["text_length"]),
                                "phase": "text",
                                "branch": "text",
                                "step": None,
                            },
                            initial_states={"input_ids": tok["input_ids"].clone()},
                        )
                    )
                members.setdefault(lane_key, []).append((rt, role))
        return lanes, members

    def _finish_text_task(self, rt: TaskRuntime) -> None:
        """Move a task from text encoding to its first denoise/VAE action."""
        rt.text_done = True
        self._save_prompt_file(rt)
        resume = rt.resume_step
        rt.step = resume
        rt.completed_steps = resume
        if resume > 0 and not self._load_latent(rt, resume - 1):
            resume = 0
            rt.step = 0
            rt.completed_steps = 0
            rt.resume_step = 0
        if resume == 0:
            h = rt.height // 16
            w = rt.width // 16
            gen = torch.Generator(device="cpu").manual_seed(int(rt.seed))
            rt.current_latent = torch.randn(
                (1, 128, h, w), generator=gen, dtype=torch.float32
            ).contiguous()
        if rt.step >= rt.steps:
            rt.action = "vae"
        else:
            rt.action = "both" if rt.cfg_enabled() else "cond"

    def run_text(self, tasks: list[TaskRuntime]) -> bool:
        """Encode prompts, reusing cached embeddings by text."""
        for rt in tasks:
            for role, text in (
                ("positive", rt.prompt),
                ("negative", rt.negative_prompt),
            ):
                if role not in rt.prompt_states:
                    cached = self._load_prompt_cache(text, rt.max_sequence_length)
                    if cached is not None:
                        rt.prompt_states[role] = cached
        lanes, members = self._build_text_lanes(tasks)
        if not lanes:
            # All requested prompts may already be loaded from a snapshot.
            for rt in tasks:
                if (
                    all(role in rt.prompt_states for role in ("positive", "negative"))
                    and not rt.text_done
                ):
                    self._finish_text_task(rt)
            return False
        run_graph(
            self._text_graph(),
            lanes,
            self.weight_store,
            self.device,
            on_error=self._on_lane_error,
        )

        touched: set[str] = set()
        for lane in lanes:
            if lane.status == "done" and lane.outputs is not None:
                hidden = lane.outputs["hidden"].to(torch.bfloat16).contiguous()
                cached_text = members[lane.key][0][0]
                first_role = members[lane.key][0][1]
                first_text = (
                    cached_text.prompt
                    if first_role == "positive"
                    else cached_text.negative_prompt
                )
                self._save_prompt_cache(
                    first_text,
                    cached_text.max_sequence_length,
                    hidden,
                    int(lane.meta["text_length"]),
                )
                for rt, role in members[lane.key]:
                    rt.prompt_states[role] = {
                        "hidden": hidden,
                        "text_length": int(lane.meta["text_length"]),
                    }
                    touched.add(rt.id)
            elif lane.status == "error":
                for rt, _role in members[lane.key]:
                    rt.error = f"text encoder failed: {lane.error or lane.status}"
                    rt.error_phase = "text"
                    rt.action = "error"
        for rt in tasks:
            if (
                rt.id in touched
                and not rt.text_done
                and all(role in rt.prompt_states for role in ("positive", "negative"))
            ):
                self._finish_text_task(rt)
        return True

    # ------------------------------------------------------------- branch groups
    def group_key(self, rt: TaskRuntime) -> tuple:
        if rt.action == "both":
            return ("both", rt.width, rt.height)
        if rt.action == "cond":
            return ("cond", rt.width, rt.height)
        if rt.action == "uncond":
            skip = tuple(rt.skip_layers) if rt.skip_active() else ()
            return ("uncond", rt.width, rt.height, skip)
        if rt.action == "slg":
            return ("slg", rt.width, rt.height, tuple(rt.slg_layers))
        if rt.action == "guidance":
            return (
                "guidance",
                rt.guidance_mode(),
                round(float(rt.guidance_scale), 6),
                round(float(rt.slg_factor), 6),
            )
        if rt.action == "vae":
            return ("vae",)
        return (rt.action,)

    def _branch_lanes(self, action: str, tasks: list[TaskRuntime]) -> list[LaneJob]:
        """Build one lane per task for a DiT/guidance/VAE graph."""
        lanes: list[LaneJob] = []
        for rt in tasks:
            rt.ensure_timesteps()
            if rt.current_latent is None:
                raise RuntimeError(f"task {rt.id} has no current latent")
            latent = rt.current_latent
            timesteps = rt.timesteps
            sigmas = rt.sigmas
            if timesteps is None or sigmas is None:
                raise RuntimeError(f"task {rt.id} has no timestep schedule")
            meta: dict[str, Any]
            initial: dict[str, torch.Tensor]
            if action in ("cond", "uncond", "slg"):
                role = "negative" if action == "uncond" else "positive"
                timestep = timesteps[rt.step].to(torch.float32).reshape(1)
                meta = {
                    "text_length": int(rt.prompt_states[role]["text_length"]),
                    "latent_h": rt.height // 16,
                    "latent_w": rt.width // 16,
                    "timestep": timestep,
                    "step": int(rt.step),
                    "branch": action,
                    "phase": action,
                }
                initial = {
                    "latents": latent,
                    "context": rt.prompt_states[role]["hidden"][0],
                    "timestep": timestep,
                }
            elif action == "guidance":
                mode = rt.guidance_mode()
                if rt.cond_pred is None:
                    raise RuntimeError(f"task {rt.id} has no positive prediction")
                initial = {
                    "latents": latent,
                    "sigma": sigmas[rt.step].reshape(1),
                    "sigma_next": sigmas[rt.step + 1].reshape(1),
                    "cond": rt.cond_pred,
                }
                if mode in ("cfg", "cfg_slg"):
                    if rt.uncond_pred is None:
                        raise RuntimeError(f"task {rt.id} has no negative prediction")
                    initial["uncond"] = rt.uncond_pred
                if mode in ("slg", "cfg_slg"):
                    if rt.slg_pred is None:
                        raise RuntimeError(f"task {rt.id} has no SLG prediction")
                    initial["cond_skip"] = rt.slg_pred
                meta = {
                    "step": int(rt.step),
                    "branch": "guidance",
                    "phase": "guidance",
                    "guidance_mode": mode,
                    "guidance_scale": float(rt.guidance_scale),
                    "slg_scale": float(rt.slg_factor),
                }
            elif action == "vae":
                initial = {"latents": latent}
                meta = {
                    "latent_h": rt.height // 16,
                    "latent_w": rt.width // 16,
                    "height": rt.height,
                    "width": rt.width,
                    "phase": "vae",
                    "branch": "vae",
                    "step": None,
                }
            else:
                continue
            lanes.append(
                LaneJob(
                    key=rt.id,
                    task_id=rt.id,
                    role=None,
                    meta=meta,
                    initial_states=initial,
                )
            )
        return lanes

    def _save_vae_image(self, rt: TaskRuntime, images: torch.Tensor) -> str:
        self.images_dir.mkdir(parents=True, exist_ok=True)
        x = images.detach().float().cpu()
        if x.ndim == 4:
            x = x[0]
        x = (x * 0.5 + 0.5).clamp(0, 1)
        arr = (x.permute(1, 2, 0).numpy() * 255.0).round().astype("uint8")
        path = self.images_dir / f"{rt.id}.png"
        tmp = self.images_dir / f"{rt.id}.png.tmp"
        Image.fromarray(arr).save(tmp, format="PNG")
        os.replace(tmp, path)
        return path.name

    def _both_lanes(self, tasks: list[TaskRuntime]) -> list[LaneJob]:
        """Build cond and uncond lanes for one shared weight pass."""
        lanes: list[LaneJob] = []
        for rt in tasks:
            rt.ensure_timesteps()
            if rt.current_latent is None:
                raise RuntimeError(f"task {rt.id} has no current latent")
            if rt.timesteps is None:
                raise RuntimeError(f"task {rt.id} has no timestep schedule")
            timestep = rt.timesteps[rt.step].to(torch.float32).reshape(1)
            for branch, role in (("cond", "positive"), ("uncond", "negative")):
                context = rt.prompt_states.get(role)
                if context is None:
                    raise RuntimeError(f"task {rt.id} is missing {role} prompt state")
                lanes.append(
                    LaneJob(
                        key=f"{rt.id}:{branch}",
                        task_id=rt.id,
                        role=role,
                        meta={
                            "text_length": int(context["text_length"]),
                            "latent_h": rt.height // 16,
                            "latent_w": rt.width // 16,
                            "timestep": timestep,
                            "step": int(rt.step),
                            "branch": branch,
                            "phase": branch,
                        },
                        initial_states={
                            "latents": rt.current_latent,
                            "context": context["hidden"][0],
                            "timestep": timestep,
                        },
                        skip_layers=(
                            tuple(rt.skip_layers)
                            if branch == "uncond" and rt.skip_active()
                            else ()
                        ),
                    )
                )
        return lanes

    def run_both(self, tasks: list[TaskRuntime]) -> bool:
        """Run cond+uncond in one full graph, sharing every layer's weights."""
        if not tasks:
            return False
        width, height = tasks[0].width, tasks[0].height
        if any(rt.width != width or rt.height != height for rt in tasks):
            raise ValueError("run_both requires same-size tasks")
        lanes = self._both_lanes(tasks)
        if not lanes:
            return False
        # Run the full cond graph; uncond lanes skip their layer rows.
        graph = self.dit_graph(width, height, skip=())
        run_graph(
            graph, lanes, self.weight_store, self.device, on_error=self._on_lane_error
        )
        by_key = {lane.key: lane for lane in lanes}
        for rt in tasks:
            cond_lane = by_key[f"{rt.id}:cond"]
            uncond_lane = by_key[f"{rt.id}:uncond"]
            if (
                cond_lane.status == "done"
                and uncond_lane.status == "done"
                and cond_lane.outputs is not None
                and uncond_lane.outputs is not None
            ):
                rt.cond_pred = cond_lane.outputs["pred"].to(torch.bfloat16).contiguous()
                rt.uncond_pred = (
                    uncond_lane.outputs["pred"].to(torch.bfloat16).contiguous()
                )
                rt.action = "slg" if rt.slg_active() else "guidance"
        return True

    def run_branch(self, action: str, tasks: list[TaskRuntime], graph: Graph) -> bool:
        """Execute one branch graph and advance task states for all lanes."""
        lanes = self._branch_lanes(action, tasks)
        if not lanes:
            return False
        run_graph(
            graph, lanes, self.weight_store, self.device, on_error=self._on_lane_error
        )

        for lane in lanes:
            rt = self.tasks.get(lane.task_id)
            if rt is None or lane.status != "done" or lane.outputs is None:
                continue
            out = lane.outputs
            if action == "cond":
                rt.cond_pred = out["pred"].to(torch.bfloat16).contiguous()
                rt.action = (
                    "uncond"
                    if rt.cfg_enabled()
                    else ("slg" if rt.slg_active() else "guidance")
                )
            elif action == "uncond":
                rt.uncond_pred = out["pred"].to(torch.bfloat16).contiguous()
                rt.action = "slg" if rt.slg_active() else "guidance"
            elif action == "slg":
                rt.slg_pred = out["pred"].to(torch.bfloat16).contiguous()
                rt.action = "guidance"
            elif action == "guidance":
                rt.current_latent = out["next_latent"].float().cpu().contiguous()
                rt.step += 1
                rt.completed_steps = rt.step
                self._save_latent(rt, rt.step - 1)
                rt.cond_pred = None
                rt.uncond_pred = None
                rt.slg_pred = None
                if rt.step >= rt.steps:
                    rt.action = "vae"
                else:
                    rt.action = "both" if rt.cfg_enabled() else "cond"
            elif action == "vae":
                self._save_vae_image(rt, out["images"])
                rt.action = "done"
                rt.step = rt.steps
                rt.completed_steps = rt.steps
                with self._lock:
                    self.tasks.pop(rt.id, None)
        return True

    # ------------------------------------------------- tiled VAE (large sizes)
    def _run_vae_tiled_one(self, rt: TaskRuntime) -> torch.Tensor:
        """Decode one latent using the memory-bounded three-segment VAE path.

        1. mid prefix rows (H/8) through the ordinary row runner;
        2. full-image up blocks (H/4) through the GPU-resident row executor;
        3. high-resolution tail through the spatially tiled fused driver.
        The split keeps a 2048-level decode within a bounded VRAM budget.
        """
        vae = vae_component
        cfg = vae.VaeConfig()
        mid_keep = vae.vae_mid_keep_state()
        prefix_keep = vae.vae_prefix_keep_state()
        meta: dict[str, Any] = {
            "branch": "vae",
            "phase": "vae",
            "step": None,
            "height": rt.height,
            "width": rt.width,
        }
        LOG.debug("VAE tiled %s %sx%s", rt.id, rt.width, rt.height)

        if rt.current_latent is None:
            raise RuntimeError(f"task {rt.id} has no current latent")
        mid_lane = LaneJob(
            key=rt.id,
            task_id=rt.id,
            role=None,
            meta=meta,
            initial_states={"latents": rt.current_latent},
        )
        run_graph(
            vae.build_vae_mid_prefix_graph(),
            [mid_lane],
            self.weight_store,
            self.device,
            on_error=self._on_lane_error,
        )
        if mid_lane.status != "done" or mid_lane.outputs is None:
            raise RuntimeError(
                mid_lane.error or f"VAE mid prefix failed ({mid_lane.status})"
            )
        mid_state = mid_lane.outputs[mid_keep].to(self.device)
        del mid_lane

        lane_ctx = Lane(rt.id, meta)
        gpu_segment = vae._run_gpu_rows(
            vae.vae_gpu_segment_rows(),
            {mid_keep: mid_state},
            self.weight_store,
            device=self.device,
            keep={prefix_keep},
            lane=lane_ctx,
        )
        prefix_state = gpu_segment[prefix_keep].to(self.device)
        del gpu_segment, mid_state
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        tiled_rows = vae.vae_tiled_region_rows()
        tiled_keys: list[str] = []
        seen: set[str] = set()
        for row in tiled_rows:
            for key in row.weights:
                if key not in seen:
                    seen.add(key)
                    tiled_keys.append(key)
        tiled_weights = (
            self.weight_store.load_many(tiled_keys, device=self.device)
            if tiled_keys
            else {}
        )
        image, _meta = vae._tiled_decode_highres(
            [prefix_state],
            rt.height,
            rt.width,
            cfg,
            tiled_weights,
            tile=int(cfg.default_tile),
            halo=int(cfg.default_halo),
            device=self.device,
        )
        del tiled_weights, prefix_state, _meta
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return image

    def run_vae_tiled(self, tasks: list[TaskRuntime]) -> bool:
        """Decode a group of tasks through the tiled VAE and save PNGs."""
        for rt in tasks:
            LOG.debug("vae-tiled %s@%s: %sx%s", rt.id, rt.step, rt.height, rt.width)
            try:
                image = self._run_vae_tiled_one(rt)
                self._save_vae_image(rt, image)
            except Exception as exc:  # noqa: BLE001 - record VAE failure on the task
                LOG.warning(
                    "tiled VAE failed for %s: %s: %s", rt.id, type(exc).__name__, exc
                )
                rt.error = f"{type(exc).__name__}: {exc}"
                rt.error_phase = "vae"
                rt.action = "error"
                continue
            rt.action = "done"
            rt.step = rt.steps
            rt.completed_steps = rt.steps
            with self._lock:
                self.tasks.pop(rt.id, None)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        return True
