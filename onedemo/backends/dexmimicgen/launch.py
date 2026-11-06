"""Launch the nine source DexMimicGen experiments with portable input paths."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = ROOT / "train_configs" / "dexmimicgen"


def experiment_commands(args, overrides):
    experiments = json.loads((CONFIG_ROOT / "experiments.json").read_text())
    tasks = list(experiments["tasks"]) if args.task == "all" else [args.task]
    if any(task not in experiments["tasks"] for task in tasks):
        raise ValueError("unknown task; choose all or " + ", ".join(experiments["tasks"]))
    seeds = args.seeds if args.seeds is not None else experiments["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("seeds must be distinct non-negative integers")
    for task in tasks:
        spec = experiments["tasks"][task]
        for seed in seeds:
            run_name = spec["run_name"] + "_seed" + str(seed)
            command = [sys.executable, "-m", "onedemo.backends.dexmimicgen.train",
                       "--config", str(CONFIG_ROOT / spec["config"]),
                       "--dataset", str(Path(args.dataset_root).expanduser().resolve() / spec["dataset"]),
                       "--demo-key", spec["demo_key"],
                       "--run-name", run_name,
                       "--output-dir", str(Path(args.output_dir).expanduser().resolve()),
                       "--device", spec["device"], "--seed", str(seed),
                       "--train-component", "alternating",
                       "--alternating-warmup-seg-updates", "4",
                       "--alternating-seg-updates", "1", "--alternating-warp-updates", "2",
                       "--residual-dim", "6", "--residual-frame", "anchor",
                       "--residual-pos-scale", str(spec["residual_pos_scale"]),
                       "--residual-rot-scale", str(spec["residual_rot_scale"]),
                       "--explore-eps-start", "0.0", "--explore-eps-end", "0.0",
                       "--explore-anneal-frac", "1.0", "--no-anneal-lr",
                       "--batch-size", "2048", "--num-workers", str(spec["num_workers"]),
                       "--commit-steps", "5", "--num-updates", str(spec["num_updates"]),
                       "--num-minibatches", "32", "--update-epochs", "4",
                       "--eval-every", "5", "--eval-episodes", "1024",
                       "--swanlab-project-name", "DexMimicGen"]
            if args.track:
                command.append("--track")
            yield command + list(overrides)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("task", help="all, assembly, threading, transport, pouring, coffee, box_cleanup, drawer_cleanup, tray_lift, can_sort")
    parser.add_argument("--dataset-root", default=os.environ.get("DATASET_ROOT", str(ROOT / "data/dexmimicgen/references")))
    parser.add_argument("--output-dir", default="runs/dexmimicgen_option_ppo")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--no-track", dest="track", action="store_false")
    parser.add_argument("--dry-run", action="store_true")
    args, overrides = parser.parse_known_args()
    if overrides[:1] == ["--"]:
        overrides = overrides[1:]
    # Workflow owns these paths and identities so overwrite checks stay authoritative.
    protected = {"--run-name", "--config", "--dataset", "--seed"}
    if any(value.split("=", 1)[0] in protected for value in overrides):
        parser.error("use the workflow's task, --dataset-root and --seeds to select inputs")
    try:
        commands = list(experiment_commands(args, overrides))
    except ValueError as error:
        parser.error(str(error))
    for command in commands:
        print(shlex.join(command), flush=True)
        if args.dry_run:
            continue
        for flag in ("--dataset", "--config"):
            path = Path(command[command.index(flag) + 1])
            if not path.is_file():
                parser.error(f"missing input: {path}")
        environment = os.environ.copy()
        cache = Path(tempfile.gettempdir()) / ("onedemo-dexmimicgen-" + str(os.getuid()))
        environment.setdefault("NUMBA_CACHE_DIR", str(cache / "numba"))
        environment.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
        environment.setdefault("MUJOCO_GL", "egl")
        environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            environment[variable] = "1"
        subprocess.run(command, cwd=ROOT, env=environment, check=True)


if __name__ == "__main__":
    main()
