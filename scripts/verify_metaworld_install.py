"""Check reproduction dependencies, MetaWorld provenance, and optional simulation."""

import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="reset and step a MetaWorld environment")
    parser.add_argument("--render", action="store_true", help="also render one RGB frame; requires OpenGL")
    args = parser.parse_args()
    failures = []
    if sys.version_info[:2] != (3, 10):
        failures.append("Expected Python 3.10")
    for line in (ROOT / "requirements/metaworld-constraints.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==", 1)
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            failures.append(f"{name}: missing (expected {expected})")
            continue
        if actual != expected:
            failures.append(f"{name}: {actual} (expected {expected})")
    expected_source = json.loads((ROOT / "requirements/metaworld-source.json").read_text())
    try:
        direct = json.loads(metadata.distribution("metaworld").read_text("direct_url.json") or "{}")
        commit = direct.get("vcs_info", {}).get("commit_id")
        if direct.get("dir_info", {}).get("editable"):
            checkout = unquote(urlparse(direct["url"]).path)
            commit = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
            changes = subprocess.check_output(["git", "-C", checkout, "status", "--porcelain"], text=True)
            if changes:
                failures.append("MetaWorld checkout contains local changes")
        if commit != expected_source["commit"]:
            failures.append(f"MetaWorld commit: {commit!r} (expected {expected_source['commit']})")
    except (metadata.PackageNotFoundError, OSError, subprocess.CalledProcessError, ValueError) as error:
        failures.append(f"Cannot verify MetaWorld source: {error}")
    if failures:
        raise SystemExit("Installation mismatches:\n" + "\n".join(f"  - {item}" for item in failures))
    import onedemo
    import metaworld
    import numpy as np
    import torch
    print(f"OneDemo: {onedemo.__file__}")
    print(f"MetaWorld: {metaworld.__file__} @ {expected_source['commit']}")
    print(f"PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}")
    if args.smoke or args.render:
        benchmark = metaworld.MT1("pick-place-v3", seed=0)
        kwargs = {"render_mode": "rgb_array", "width": 64, "height": 64} if args.render else {}
        env = benchmark.train_classes["pick-place-v3"](**kwargs)
        try:
            env.set_task(benchmark.train_tasks[0])
            observation, _ = env.reset(seed=0)
            assert np.isfinite(observation).all()
            observation, reward, _, _, _ = env.step(np.zeros(env.action_space.shape))
            assert np.isfinite(observation).all() and np.isfinite(reward)
            if args.render:
                frame = env.render()
                assert frame.shape == (64, 64, 3), frame.shape
                print("RGB rendering passed.")
            print("MetaWorld reset and simulation step passed.")
        finally:
            env.close()
    print("Installation verification passed.")


if __name__ == "__main__":
    main()
