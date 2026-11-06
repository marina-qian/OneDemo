"""Evaluate a BC checkpoint using OneDemo's target-pose action wrapper.

Arguments are forwarded to robomimic.scripts.run_trained_agent.
"""
import os
import runpy


def main():
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/onedemo-dexmimicgen-bc/numba")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/onedemo-dexmimicgen-bc/matplotlib")
    os.environ.setdefault("MUJOCO_GL", "egl")
    from onedemo.backends.dexmimicgen.bc import install_target_pose_wrapper
    install_target_pose_wrapper()
    runpy.run_module("robomimic.scripts.run_trained_agent", run_name="__main__")


if __name__ == "__main__":
    main()
