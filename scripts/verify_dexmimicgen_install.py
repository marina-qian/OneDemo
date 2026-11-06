#!/usr/bin/env python3
"""Verify reference inputs and optionally reset/step every DexMimicGen task."""

import argparse
import importlib.abc
import importlib.metadata
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/onedemo-dexmimicgen-verify/numba")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/onedemo-dexmimicgen-verify/matplotlib")
os.environ.setdefault("MUJOCO_GL", "egl")


class ExcludeLegacyPipeline(importlib.abc.MetaPathFinder):
    """Ensure validation cannot silently load code from the old pipeline."""
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"mimicgen", "train_pipeline"}:
            raise ImportError("legacy pipeline excluded by the OneDemo verifier: " + fullname)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=os.environ.get("DATASET_ROOT", str(ROOT / "data/dexmimicgen/references")))
    parser.add_argument("--task", default="all")
    parser.add_argument("--smoke", action="store_true", help="also construct, reset and step each simulator")
    args = parser.parse_args()
    sys.meta_path.insert(0, ExcludeLegacyPipeline())
    from onedemo.backends.dexmimicgen.reference import load_target_plan_reference
    from onedemo.replay.protocol import validate_reference_program, validate_replay_environment
    for package in ("torch", "numpy", "mujoco", "robosuite", "robomimic", "dexmimicgen", "h5py"):
        print(package, importlib.metadata.version(package), flush=True)
    configs = ROOT / "train_configs/dexmimicgen"
    tasks = json.loads((configs / "experiments.json").read_text())["tasks"]
    if args.task != "all":
        if args.task not in tasks:
            parser.error("unknown task: " + args.task)
        tasks = {args.task: tasks[args.task]}
    for task, spec in tasks.items():
        dataset = Path(args.dataset_root).expanduser().resolve() / spec["dataset"]
        config = configs / spec["config"]
        key = spec["demo_key"]
        reference = load_target_plan_reference(dataset, config, key)
        program = validate_reference_program(reference)
        print(f"{task}: {key}, horizon={program.trajectory_length}, phases={program.phase_sequences}", flush=True)
        if args.smoke:
            from onedemo.backends.dexmimicgen.replay import make_robosuite_warp_replay_env
            replay = make_robosuite_warp_replay_env(dataset, config, key)
            try:
                validate_replay_environment(replay)
                observation = replay.reset(seed=0)
                assert observation.shape == (replay.observation_dim,)
                for arm, sequence in enumerate(replay.reference.phase_sequences):
                    replay.set_phase_target_plan(0, arm_index=arm)
                replay.step()
            finally:
                replay.close()
    print("DexMimicGen validation passed; legacy pipeline imports were excluded.")


if __name__ == "__main__":
    main()
