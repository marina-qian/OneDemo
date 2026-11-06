import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from onedemo.backends.dexmimicgen.create_dataset import (
    _checkpoint_spec,
    _observation_spec,
    build_parser,
)


class GenerateOptionPolicyDatasetTest(unittest.TestCase):

    def test_generation_uses_the_explicit_demo_for_camera_and_action_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = root / "source.hdf5"
            config_path = root / "task.json"
            config_path.write_text("{}")
            with h5py.File(dataset_path, "w") as dataset:
                dataset.create_group("data/demo_0/obs/wrong_camera_image")
                dataset.create_group("data/demo_144/obs/agentview_image")
                dataset.create_group("data/demo_144/action_dict/right_abs_pos")
            args = build_parser().parse_args([
                "--checkpoint", str(root / "checkpoint.pt"),
                "--output", str(root / "generated.hdf5"),
                "--dataset", str(dataset_path), "--config", str(config_path),
                "--demo-key", "demo_144",
            ])
            payload = {"args": {
                "demo_key": "demo_0", "commit_steps": 5,
                "num_duration_bins": 40, "residual_dim": 6,
                "residual_logstd_init": -0.7, "residual_pos_scale": 0.01,
                "residual_rot_scale": 0.5236, "residual_frame": "anchor",
                "num_demo_ids": 1, "demo_embedding_dim": 16,
            }}
            spec = _checkpoint_spec(args, payload)
            self.assertEqual(spec["demo_key"], "demo_144")
            self.assertEqual(spec["camera_names"], ("agentview",))
            self.assertEqual(spec["action_representation"], "absolute")
            payload["args"]["num_demo_ids"] = 2
            with self.assertRaisesRegex(ValueError, "single-demo"):
                _checkpoint_spec(args, payload)

    def test_observation_spec_omits_dataset_only_object_aggregate(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset_path = Path(directory) / "source.hdf5"
            with h5py.File(dataset_path, "w") as dataset:
                observations = dataset.create_group("data/demo_0/obs")
                observations.create_dataset("object", data=np.ones((2, 7)))
                observations.create_dataset(
                    "agentview_image", data=np.ones((2, 4, 4, 3), dtype=np.uint8)
                )
                observations.create_dataset(
                    "robot0_eef_pos", data=np.ones((2, 3), dtype=np.float32)
                )

            keys, defaults = _observation_spec(dataset_path, "demo_0")

        self.assertEqual(keys, ("agentview_image", "robot0_eef_pos"))
        self.assertNotIn("object", defaults)


if __name__ == "__main__":
    unittest.main()
