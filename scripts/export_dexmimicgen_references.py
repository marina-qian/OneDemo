#!/usr/bin/env python3
"""Extract the exact single demos used by the nine released Option-PPO runs.

Cross-check generated-dataset provenance, checkpoint metadata, and the original
selection records. Write standalone HDF5 files with portable provenance and
checksums; selection records are never required to consume the result.
"""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from onedemo.backends.dexmimicgen.reference import load_target_plan_reference
from onedemo.replay.protocol import validate_reference_program

GENERATED_DATASETS = {
    "assembly": "two_arm_three_piece_assembly_target_pose_1000.hdf5",
    "threading": "two_arm_threading_target_pose_1000.hdf5",
    "transport": "two_arm_transport_target_pose_1000.hdf5",
    "pouring": "two_arm_pouring_mujoco_alternating_2048.hdf5",
    "coffee": "two_arm_coffee_mujoco_alternating_2048.hdf5",
    "box_cleanup": "two_arm_box_cleanup_target_pose_1000.hdf5",
    "drawer_cleanup": "two_arm_drawer_cleanup_target_pose_1000.hdf5",
    "tray_lift": "two_arm_lift_tray_target_pose_1000.hdf5",
    "can_sort": "two_arm_can_sort_random_target_pose_1000.hdf5",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def equal_attributes(source, target):
    if set(source.attrs) != set(target.attrs):
        raise ValueError(f"attribute names differ at {source.name}")
    for key in source.attrs:
        np.testing.assert_equal(source.attrs[key], target.attrs[key], err_msg=f"{source.name}@{key}")


def verify_episode_copy(source, target):
    """Compare every value and attribute, including images, in bounded blocks."""
    equal_attributes(source, target)
    if isinstance(source, h5py.Group):
        if set(source) != set(target):
            raise ValueError(f"group members differ at {source.name}")
        for key in source:
            verify_episode_copy(source[key], target[key])
        return
    if source.shape != target.shape or source.dtype != target.dtype:
        raise ValueError(f"dataset schema differs at {source.name}")
    if source.shape == ():
        np.testing.assert_equal(source[()], target[()], err_msg=source.name)
        return
    row_bytes = max(1, int(np.prod(source.shape[1:])) * source.dtype.itemsize)
    block_rows = max(1, (4 * 1024 * 1024) // row_bytes)
    for start in range(0, source.shape[0], block_rows):
        np.testing.assert_equal(source[start:start + block_rows], target[start:start + block_rows], err_msg=source.name)


def export_reference(source_path, output_path, demo_key, config_path):
    """Preserve one full episode; correct subset-level counts and filter keys."""
    source_reference = load_target_plan_reference(source_path, config_path, demo_key)
    validate_reference_program(source_reference)
    with h5py.File(source_path, "r") as source, h5py.File(output_path, "x") as target:
        for key, value in source.attrs.items():
            target.attrs[key] = value
        data = target.create_group("data")
        for key, value in source["data"].attrs.items():
            data.attrs[key] = value
        # Expand links so the extract does not depend on the source file.
        source.copy(source["data"][demo_key], data, name=demo_key,
                    expand_soft=True, expand_external=True, expand_refs=True)
        data.attrs["total"] = source_reference.trajectory_length
        data[demo_key].attrs["num_samples"] = source_reference.trajectory_length
        if "mask" in source:
            masks = target.create_group("mask")
            for key, values in source["mask"].items():
                members = [value.decode() if isinstance(value, bytes) else str(value) for value in values[:]]
                if demo_key in members:
                    mask = masks.create_dataset(key, data=np.asarray([demo_key.encode()]))
                    for attr, value in values.attrs.items():
                        mask.attrs[attr] = value
        verify_episode_copy(source["data"][demo_key], data[demo_key])
        if data.attrs["env_args"] != source["data"].attrs["env_args"]:
            raise ValueError("environment/controller metadata changed")
    exported = load_target_plan_reference(output_path, config_path, demo_key)
    validate_reference_program(exported)
    return source_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="interfaced source HDF5 directory")
    parser.add_argument("--generated-root", type=Path, required=True, help="directory containing the nine generated datasets")
    parser.add_argument("--checkpoint-root", type=Path, required=True, help="original demo_aug/runs directory")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/dexmimicgen/references")
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        parser.error(f"refusing to overwrite existing output: {output}")
    specs = json.loads((ROOT / "train_configs/dexmimicgen/experiments.json").read_text())["tasks"]
    entries = []
    # Resolve the effective demo before writing anything.
    for task, spec in specs.items():
        generated = args.generated_root / GENERATED_DATASETS[task]
        checkpoint = args.checkpoint_root / spec["run_name"] / "best_ckpt.pt"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        checkpoint_args = payload.get("args", {})
        keys = payload.get("source_demo_keys", checkpoint_args.get("source_demo_keys"))
        if keys != [spec["demo_key"]]:
            raise ValueError(f"{task}: checkpoint effective demo differs from the release config: {keys}")
        selection_path = Path(payload.get("source_demo_manifest") or checkpoint_args["source_demo_manifest"])
        if not selection_path.is_absolute():
            selection_path = args.checkpoint_root.parent / selection_path
        selection = json.loads(selection_path.read_text())
        if selection.get("enabled_demo_keys", selection.get("representative_demo_keys")) != keys:
            raise ValueError(f"{task}: checkpoint and original selection record disagree")
        with h5py.File(generated, "r") as dataset:
            attributes = dataset["data"].attrs
            recorded_checkpoint = Path(attributes["generator_checkpoint"])
            if (recorded_checkpoint.parent.name, recorded_checkpoint.name) != (spec["run_name"], "best_ckpt.pt"):
                raise ValueError(f"{task}: generated dataset records a different checkpoint")
            if json.loads(attributes["source_demo_keys"]) != keys:
                raise ValueError(f"{task}: generated dataset records a different effective demo")
            if Path(attributes["source_dataset"]).name != spec["dataset"]:
                raise ValueError(f"{task}: generated dataset records a different source dataset")
        entries.append((task, spec, checkpoint, payload))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".reference-export-", dir=output.parent) as directory:
        staging = Path(directory) / "references"
        staging.mkdir()
        report = {
            "format_version": 1,
            "description": "One exact source demonstration per DexMimicGen task; no reference selection at runtime.",
            "upstream": {
                "dataset": "https://huggingface.co/datasets/MimicGen/dexmimicgen_datasets",
                "repository": "https://github.com/NVlabs/dexmimicgen",
                "reference_bundle_license": "CC-BY-NC-SA-4.0",
                "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
                "license_basis": "The nine source trajectories come from the official Hugging Face generated datasets. This reference bundle follows that dataset card's CC-BY-NC-SA-4.0 designation; OneDemo's annotations and single-demo extracts are shared under the same terms.",
                "repository_license_note": "The DexMimicGen GitHub README says CC-BY-4.0 for datasets, while the official Hugging Face dataset card says CC-BY-NC-SA-4.0. This bundle uses the dataset-specific card's more restrictive designation.",
            },
            "tasks": {},
        }
        for task, spec, checkpoint, payload in entries:
            destination = staging / spec["dataset"]
            config = ROOT / "train_configs/dexmimicgen" / spec["config"]
            reference = export_reference(args.source_root / spec["dataset"], destination, spec["demo_key"], config)
            report["tasks"][task] = {
                "file": destination.name,
                "demo_key": spec["demo_key"],
                "original_source_file": spec["dataset"],
                "upstream_generated_file": spec["dataset"].replace("_with_interface.hdf5", ".hdf5"),
                "generated_dataset": GENERATED_DATASETS[task],
                "checkpoint": spec["run_name"] + "/best_ckpt.pt",
                "checkpoint_sha256": sha256(checkpoint),
                "training_seed": payload["args"]["seed"],
                "checkpoint_update": payload.get("update"),
                "task_config": "train_configs/dexmimicgen/" + spec["config"],
                "task_config_sha256": sha256(config),
                "steps": reference.trajectory_length,
                "arm_names": list(reference.arm_names),
                "phase_sequences": [list(sequence) for sequence in reference.phase_sequences],
                "bytes": destination.stat().st_size,
                "sha256": sha256(destination),
                "verification": "Every episode dataset and attribute compared against the source; reference loader passed.",
            }
            print(f"{task}: {spec['demo_key']}, {reference.trajectory_length} steps, {destination.stat().st_size / 2**20:.2f} MiB", flush=True)
        (staging / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")
        (staging / "SHA256SUMS").write_text("".join(f"{entry['sha256']}  {entry['file']}\n" for entry in report["tasks"].values()))
        (staging / "README.md").write_text('''# DexMimicGen single-demo reference extracts

Each HDF5 file contains exactly the original demo used by the corresponding
Option-PPO checkpoint. Original demo IDs are preserved. The full episode is
copied, including images, actions, states, datagen_info, object poses, and
controller/environment metadata. Dataset totals are corrected to the subset.
Array values and episode attributes are unchanged. No nearest-neighbor
selection or source manifest is needed at runtime.

`provenance.json` records the effective demo ID, checkpoint hash, local source
filename, corresponding file in the official generated dataset,
matching generated dataset, and verification result. `SHA256SUMS` verifies the
extracted files. This is provenance, not a runtime selection configuration.

From the OneDemo repository root:

```bash
export DATASET_ROOT="$PWD/data/dexmimicgen/references"
python scripts/verify_dexmimicgen_install.py --dataset-root "$DATASET_ROOT"
bash scripts/train_dexmimicgen.sh threading --seeds 1 --dry-run
```

These are reference inputs, not the 1,000-episode generated training datasets.
The full interfaced source datasets are no longer needed to run OneDemo with
these references. Simulator packages and their assets remain dependencies.
Stored MuJoCo XML/metadata are copied verbatim, including original asset paths;
OneDemo builds the installed simulator from environment metadata and does not
load that stored XML for reference training.

## Data license and attribution

Source: the nine task files under [DexMimicGen generated datasets](https://huggingface.co/datasets/MimicGen/dexmimicgen_datasets/tree/main/generated)
by the DexMimicGen authors (Zhenyu Jiang, Yuqi Xie, Kevin Lin, Zhenjia Xu,
Weikang Wan, Ajay Mandlekar, Linxi Fan, and Yuke Zhu).
Paper: [DexMimicGen: Automated Data Generation for Bimanual Dexterous Manipulation
via Imitation Learning](https://arxiv.org/abs/2410.24185), ICRA 2025.

OneDemo modifications: the selected trajectories were annotated with replay
interfaces and extracted into one-demo subsets. Original episode arrays and
attributes in the interfaced source files are preserved; dataset-level totals
were corrected for the subsets.

This reference bundle follows the official [dataset card's CC BY-NC-SA 4.0
designation](https://huggingface.co/datasets/MimicGen/dexmimicgen_datasets/blob/main/README.md).
OneDemo's interface annotations and subset packaging are also shared under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The [DexMimicGen GitHub README](https://github.com/NVlabs/dexmimicgen#license)
instead says CC BY 4.0 for datasets; we use the dataset-specific card's more
restrictive terms for this bundle. OneDemo's code license does not apply to
these HDF5 files. Preserve this notice and identify the modifications above
when redistributing them.
''')
        staging.rename(output)
    print(f"Wrote {len(entries)} verified single-demo extracts to {output}")


if __name__ == "__main__":
    main()
