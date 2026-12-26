"""GridPipe MOSS-Image-SFT task list.

Run from the repository root:
    export MOSS_IMAGE_DIR=/path/to/MOSS-Image-SFT
    uv run python work.py                 # edit the task list in work.py first
    uv run python work.py --single-step   # one new denoise step (profiling)
    uv run python work.py --max-new-steps 3
    uv run python work.py --no-resume
    uv run python work.py --no-progress
"""

from __future__ import annotations

import argparse
import json

from gridpipe import Engine, Task
from gridpipe.engine import DEFAULT_MODEL_DIR

# Edit this list.  Task names may repeat; UUIDs must be unique (default uuid4).
# Seed = UUID.int % 2**53.
tasks = [
    Task(
        width=1024,
        height=1024,
        steps=10,
        positive="a red apple on a wooden table, soft daylight, detailed photo",
        negative="lowres, blurry, deformed",
        name="Task",
        cfg_factor=3.0,
        cfg_layers=(22,),
        slg_factor=0.0,
        slg_layers=(),
        slg_start=0.0,
        slg_stop=1.0,
    ),
    Task(
        width=1024,
        height=1024,
        steps=10,
        positive="a blue ceramic vase with white flowers on a windowsill",
        negative="lowres, blurry, deformed",
        name="Task",
        cfg_factor=3.0,
        cfg_layers=(22,),
        slg_factor=0.0,
        slg_layers=(),
        slg_start=0.0,
        slg_stop=1.0,
    ),
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--single-step",
        action="store_true",
        help="run only one new denoise step (profile mode)",
    )
    parser.add_argument(
        "--max-new-steps",
        type=int,
        default=None,
        help="stop after this many new denoise steps per task",
    )
    parser.add_argument(
        "--no-resume", action="store_true", help="ignore existing step snapshots"
    )
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--state-dir", default=None)
    parser.add_argument("--images-dir", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-nvtx", action="store_true")
    parser.add_argument(
        "--snapshot-keep",
        type=int,
        default=1,
        help="number of latest step snapshots kept per task",
    )
    parser.add_argument(
        "--max-lanes", type=int, default=16, help="maximum tasks per execution batch"
    )
    parser.add_argument(
        "--max-batch-area",
        type=int,
        default=16 * 1024 * 1024,
        help="maximum W*H pixels per batch",
    )
    parser.add_argument(
        "--no-progress", action="store_true", help="disable the progress bar"
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.single_step:
        max_new = 1
    else:
        max_new = args.max_new_steps
    engine = Engine(
        model_dir=args.model_dir,
        state_dir=args.state_dir,
        images_dir=args.images_dir,
        device=args.device,
        use_nvtx=not args.no_nvtx,
        verbose=args.verbose,
        snapshot_keep=args.snapshot_keep,
        max_lanes=args.max_lanes,
        max_batch_area=args.max_batch_area,
        progress=not args.no_progress,
    )
    engine.add_tasks(tasks)
    for t in tasks:
        print(
            f"task {t.name} uuid={t.uuid} seed={t.seed} {t.width}x{t.height} steps={t.steps}",
            flush=True,
        )
    result = engine.run_tasks(tasks, max_new_steps=max_new, resume=not args.no_resume)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
