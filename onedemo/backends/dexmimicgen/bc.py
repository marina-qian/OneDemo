"""Prepare and train the source pipeline's image BC-RNN policies."""

import argparse
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]


def prepare_config(task, dataset, output_dir, option_seed):
    path = ROOT / "train_configs/dexmimicgen/bc" / (task + ".json")
    config = json.loads(path.read_text())
    config["train"]["data"] = str(Path(dataset).expanduser().resolve())
    config["train"]["output_dir"] = str(Path(output_dir).expanduser().resolve())
    config["train"]["seed"] = 200 + option_seed
    meta = config.get("meta", {})
    if "seed" in meta.get("hp_keys", []):
        meta["hp_values"][meta["hp_keys"].index("seed")] = 200 + option_seed
    config["experiment"]["name"] = f"onedemo_{task}_bc_seed{200 + option_seed}"
    return config


def install_target_pose_wrapper():
    # Existing patched environments may still import the old pipeline in their
    # wrapper. Install OneDemo's equivalent for this process only.
    import robomimic.envs.wrappers as wrappers
    from onedemo.backends.dexmimicgen.target_pose_wrapper import TargetPoseActionWrapper
    wrappers.TargetPoseActionWrapper = TargetPoseActionWrapper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = sorted(path.stem for path in (ROOT / "train_configs/dexmimicgen/bc").glob("*.json"))
    parser.add_argument("task", choices=tasks)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", default="runs/dexmimicgen_bc")
    parser.add_argument("--option-seed", type=int, default=1,
                        help="BC seed is 200 + Option-PPO seed; generation seed is 100 + Option-PPO seed")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--stop-at-perfect", action="store_true",
                        help="stop after saving a periodic checkpoint with 50/50 rollout successes")
    args = parser.parse_args()
    if args.option_seed < 0:
        parser.error("--option-seed must be non-negative")
    if not Path(args.dataset).expanduser().is_file():
        parser.error("missing dataset: " + args.dataset)
    config = prepare_config(args.task, args.dataset, args.output_dir, args.option_seed)
    output = Path(config["train"]["output_dir"])
    experiment = output / config["experiment"]["name"]
    if experiment.exists() and not args.prepare_only:
        parser.error("refusing to overwrite existing experiment: " + str(experiment))
    destination = output / "configs" / (config["experiment"]["name"] + ".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(config, indent=2) + "\n")
    print(destination, flush=True)
    if args.prepare_only:
        return
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/onedemo-dexmimicgen-bc/numba")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/onedemo-dexmimicgen-bc/matplotlib")
    install_target_pose_wrapper()
    import robomimic.utils.train_utils as train_utils
    original_save = train_utils.save_model

    class PerfectPeriodicSuccess(Exception):
        pass

    def save_and_stop(*values, **kwargs):
        result = original_save(*values, **kwargs)
        import re
        if re.search(r"_success_1(?:\.0+)?\.pth$", str(kwargs.get("ckpt_path", ""))):
            raise PerfectPeriodicSuccess(kwargs["ckpt_path"])
        return result

    if args.stop_at_perfect:
        train_utils.save_model = save_and_stop
    original_argv = sys.argv
    sys.argv = ["robomimic.scripts.train", "--config", str(destination)]
    if args.debug:
        sys.argv.append("--debug")
    try:
        runpy.run_module("robomimic.scripts.train", run_name="__main__")
    except PerfectPeriodicSuccess as result:
        print("Stopped after saving a perfect periodic rollout checkpoint:", result, file=sys.__stdout__, flush=True)
    finally:
        train_utils.save_model = original_save
        sys.argv = original_argv


if __name__ == "__main__":
    main()
