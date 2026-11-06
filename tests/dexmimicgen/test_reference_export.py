import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from scripts.export_dexmimicgen_references import export_reference
from onedemo.backends.dexmimicgen.reference import load_target_plan_reference


class ReferenceExportTest(unittest.TestCase):
    def test_subset_is_standalone_preserves_episode_and_corrects_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.hdf5"
            output = root / "reference.hdf5"
            config = root / "task.json"
            config.write_text(json.dumps({"task": {"task_spec": {
                "place": {"object_ref": "object"},
            }}}))
            poses = np.repeat(np.eye(4)[None], 4, axis=0)
            env_args = json.dumps({"env_name": "TestEnv", "env_kwargs": {"controller": "original"}})
            with h5py.File(source, "w") as dataset:
                dataset.attrs["source_version"] = "test"
                data = dataset.create_group("data")
                data.attrs["env_args"] = env_args
                data.attrs["total"] = 1000
                data.create_group("demo_0")
                episode = data.create_group("demo_372")
                episode.attrs["num_samples"] = 4
                episode.attrs["model_file"] = "<mujoco/>"
                episode.create_dataset("actions", data=np.arange(28).reshape(4, 7))
                episode.create_dataset("states", data=np.arange(12).reshape(4, 3))
                episode.create_dataset("obs/agentview_image", data=np.zeros((4, 8, 8, 3), dtype=np.uint8), compression="gzip")
                info = episode.create_group("datagen_info")
                info.attrs["env_interface_name"] = "TestInterface"
                info.attrs["env_interface_type"] = "robosuite"
                info.create_dataset("target_pose", data=poses)
                info.create_dataset("eef_pose", data=poses)
                info.create_dataset("gripper_action", data=np.zeros((4, 1)))
                info.create_dataset("object_poses/object", data=poses)
                episode.create_dataset("action_dict/right_rel_pos", data=np.zeros((4, 3)))
                dataset.create_dataset("mask/train", data=[b"demo_0", b"demo_372"])
                dataset.create_dataset("mask/valid", data=[b"demo_0"])
            reference = export_reference(source, output, "demo_372", config)
            self.assertEqual(reference.trajectory_length, 4)
            source.unlink()
            # The reference remains loadable after removing its full source.
            loaded = load_target_plan_reference(output, config, "demo_372")
            np.testing.assert_array_equal(loaded.target_pose[:, 0], poses)
            with h5py.File(output, "r") as dataset:
                self.assertEqual(list(dataset["data"]), ["demo_372"])
                self.assertEqual(dataset["data"].attrs["total"], 4)
                self.assertEqual(dataset["data"].attrs["env_args"], env_args)
                self.assertEqual(dataset.attrs["source_version"], "test")
                self.assertEqual(dataset["data/demo_372"].attrs["model_file"], "<mujoco/>")
                self.assertEqual(dataset["data/demo_372/obs/agentview_image"].shape, (4, 8, 8, 3))
                self.assertEqual(list(dataset["mask"]), ["train"])
                np.testing.assert_array_equal(dataset["mask/train"][:], [b"demo_372"])


if __name__ == "__main__":
    unittest.main()
