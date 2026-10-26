#!/usr/bin/env python3
"""Replay a recorded Meta-World action sequence and save its video."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onedemo.backends.metaworld.data import load_metaworld_trajectory


def add_render_arguments(parser):
    parser.add_argument("--camera", default="corner")
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--raw-camera-orientation", action="store_true")


def render_reference(
    reference, output, camera="corner", width=480, height=480, fps=20,
    raw_camera_orientation=False,
):
    """Replay the serialized task and actions, streaming frames to an MP4."""
    import imageio.v2 as imageio
    import numpy as np
    from metaworld import MT1
    from metaworld.types import Task

    if width <= 0 or height <= 0 or fps <= 0:
        raise ValueError("video width, height, and fps must be positive")
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    benchmark = MT1(reference.env_name, seed=reference.benchmark_seed)
    env = benchmark.train_classes[reference.env_name](
        render_mode="rgb_array", camera_name=camera, width=width, height=height,
    )
    frames = 0
    final_info = {}
    try:
        env.seed(reference.reset_seed)
        env.set_task(Task(
            env_name=reference.env_name,
            data=reference.task_data.astype(np.uint8, copy=False).tobytes(),
        ))
        observation, _ = env.reset(seed=reference.reset_seed)
        initial_error = float(np.max(np.abs(observation - reference.observations[0])))
        if not np.isfinite(initial_error) or initial_error > 1e-8:
            raise RuntimeError(
                "serialized task reset differs from reference by {}".format(initial_error)
            )
        with imageio.get_writer(output, fps=fps, macro_block_size=1) as writer:
            def write_frame():
                frame = env.render()
                writer.append_data(frame if raw_camera_orientation else np.rot90(frame, 2))

            write_frame()
            frames += 1
            for action in reference.actions:
                _, _, terminated, truncated, final_info = env.step(action.copy())
                write_frame()
                frames += 1
                if terminated or truncated:
                    break
    finally:
        env.close()
    return {
        "output": str(output), "frames": frames,
        "success": bool(final_info.get("success", False)),
        "reset_error": initial_error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    add_render_arguments(parser)
    args = parser.parse_args()
    result = render_reference(
        load_metaworld_trajectory(args.reference), args.output,
        camera=args.camera, width=args.width, height=args.height, fps=args.fps,
        raw_camera_orientation=args.raw_camera_orientation,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
