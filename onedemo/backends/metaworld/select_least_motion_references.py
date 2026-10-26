#!/usr/bin/env python3
"""Select the successful Meta-World demo with the least end-effector travel."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onedemo.backends.metaworld.data import (
    load_metaworld_trajectory,
    collect_metaworld_trajectory,
    save_metaworld_trajectory,
)

from onedemo.backends.metaworld.render_reference import add_render_arguments, render_reference


TASKS = (
    "assembly-v3",
    "basketball-v3",
    "box-close-v3",
    "coffee-push-v3",
    "hand-insert-v3",
    "peg-insert-side-v3",
    "pick-place-v3",
    "pick-place-wall-v3",
    "push-v3",
    "push-wall-v3",
    "soccer-v3",
    "stick-pull-v3",
    "stick-push-v3",
    "sweep-v3",
    "sweep-into-v3",
)


def _score(trajectory):
    successes = np.flatnonzero(trajectory.info("success") > 0.5)
    if len(successes) == 0:
        raise ValueError("trajectory has no successful step")
    first_success = int(successes[0])
    path = trajectory.eef_positions[: first_success + 2]
    increments = np.linalg.norm(np.diff(path, axis=0), axis=1)
    return {
        "eef_path_length": float(increments.sum()),
        "eef_displacement": float(np.linalg.norm(path[-1] - path[0])),
        "first_success_step": first_success,
        "trajectory_steps": int(trajectory.trajectory_length),
    }


def _select_task(request):
    env_name, benchmark_seed, task_count, output_dir = request
    rows = []
    best = None
    best_score = None
    for task_index in range(task_count):
        try:
            trajectory = collect_metaworld_trajectory(
                env_name=env_name,
                benchmark_seed=benchmark_seed,
                task_index=task_index,
            )
            metrics = _score(trajectory)
            row = {"task_index": task_index, "status": "success", **metrics}
            rows.append(row)
            score = metrics["eef_path_length"]
            if best_score is None or score < best_score:
                best = trajectory
                best_score = score
        except Exception as exc:  # Preserve failed scripted-policy candidates.
            rows.append(
                {
                    "task_index": task_index,
                    "status": "failure",
                    "error": "{}: {}".format(type(exc).__name__, exc),
                }
            )
    if best is None:
        raise RuntimeError("no successful official-policy trajectory for {}".format(env_name))

    task_dir = output_dir / env_name
    selected_path = task_dir / "reference.npz"
    save_metaworld_trajectory(best, selected_path)
    report = {
        "schema_version": 1,
        "selection": "minimum_eef_path_length_through_first_success",
        "env_name": env_name,
        "benchmark_seed": benchmark_seed,
        "candidate_count": task_count,
        "successful_candidates": sum(row["status"] == "success" for row in rows),
        "selected_task_index": int(best.task_index),
        "selected_reference": str(selected_path),
        "selected_metrics": _score(best),
        "candidates": rows,
    }
    report_path = task_dir / "selection_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--benchmark-seed", type=int, default=0)
    parser.add_argument("--task-count", type=int, default=50)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output-dir", default="data/metaworld")
    parser.add_argument("--no-video", action="store_true", help="skip rendering selected demos")
    add_render_arguments(parser)
    args = parser.parse_args()

    if not 1 <= args.task_count <= 50:
        parser.error("--task-count must be between 1 and 50 (the MT1 task bank size)")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("--tasks must not contain duplicates")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    requests = [
        (task, args.benchmark_seed, args.task_count, output_dir)
        for task in args.tasks
    ]
    reports = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_select_task, request): request[0] for request in requests}
        for future in as_completed(futures):
            report = future.result()
            if not args.no_video:
                selected_path = Path(report["selected_reference"])
                report["video"] = render_reference(
                    load_metaworld_trajectory(selected_path), selected_path.with_suffix(".mp4"),
                    camera=args.camera, width=args.width, height=args.height, fps=args.fps,
                    raw_camera_orientation=args.raw_camera_orientation,
                )
                (selected_path.parent / "selection_report.json").write_text(
                    json.dumps(report, indent=2, sort_keys=True) + "\n"
                )
            reports.append(report)
            print(
                json.dumps(
                    {
                        "env_name": report["env_name"],
                        "selected_task_index": report["selected_task_index"],
                        **report["selected_metrics"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    summary = {
        "schema_version": 1,
        "selection": "minimum_eef_path_length_through_first_success",
        "tasks": sorted(reports, key=lambda row: row["env_name"]),
    }
    (output_dir / "selection_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
