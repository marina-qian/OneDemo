import unittest
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np

from onedemo.backends.dexmimicgen.reference import load_phase_specs, load_target_plan_reference
from onedemo.replay.protocol import validate_reference_program




class TargetPlanReferenceTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dataset = Path(directory.name) / "source.hdf5"
        self.config = Path(directory.name) / "task.json"
        self.config.write_text(json.dumps({"task": {"task_spec": {
            "grasp": {"object_ref": "square_nut"},
            "place": {"object_ref": "square_peg"},
        }}}))
        poses = np.repeat(np.eye(4)[None], 127, axis=0)
        with h5py.File(self.dataset, "w") as dataset:
            episode = dataset.create_group("data/demo_0")
            episode.create_dataset("actions", data=np.zeros((127, 7)))
            info = episode.create_group("datagen_info")
            info.create_dataset("target_pose", data=poses)
            info.create_dataset("eef_pose", data=poses)
            info.create_dataset("gripper_action", data=np.zeros((127, 1)))
            objects = info.create_group("object_poses")
            for name in ("square_nut", "square_peg"):
                objects.create_dataset(name, data=poses)

    def test_loads_conditional_live_object_ref(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "task": {
                            "task_spec": {
                                "place": {
                                    "object_ref": "blue_box",
                                    "live_object_ref": {
                                        "condition": "can_color",
                                        "cases": {
                                            "red": "red_box",
                                            "blue": "blue_box",
                                        },
                                    },
                                }
                            }
                        }
                    }
                )
            )
            _, phases = load_phase_specs(config_path)

        self.assertEqual(phases[0].object_ref, "blue_box")
        self.assertEqual(phases[0].live_object_ref({"can_color": "red"}), "red_box")
        self.assertEqual(phases[0].live_object_ref({"can_color": "blue"}), "blue_box")
        with self.assertRaisesRegex(KeyError, "can_color"):
            phases[0].live_object_ref({})

    def test_load_square_demo_zero(self):
        reference = load_target_plan_reference(self.dataset, self.config, demo_key=0)
        program = validate_reference_program(reference)
        self.assertEqual(reference.demo_key, "demo_0")
        self.assertEqual(reference.trajectory_length, 127)
        self.assertEqual(reference.target_pose.shape, (127, 1, 4, 4))
        self.assertEqual(reference.eef_pose.shape, (127, 1, 4, 4))
        self.assertEqual(reference.gripper_action.shape, (127, 1, 1))
        self.assertEqual(reference.arm_names, ("arm0",))
        self.assertEqual(reference.phase_sequences, ((0, 1),))
        self.assertEqual(reference.phase_sequence, (0, 1))
        self.assertEqual(program.num_arms, 1)
        self.assertEqual(program.num_transforms, 2)
        self.assertEqual(
            reference.phase_object_refs, ("square_nut", "square_peg")
        )
        self.assertEqual(
            set(reference.object_poses), {"square_nut", "square_peg"}
        )

    def test_missing_demo_is_rejected(self):
        with self.assertRaises(KeyError):
            load_target_plan_reference(self.dataset, self.config, demo_key="demo_999")

    def test_rejects_invalid_num_interpolation_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.json"
            for invalid_value in (-1, True, 1.5):
                config_path.write_text(
                    json.dumps(
                        {
                            "task": {
                                "task_spec": {
                                    "phase": {
                                        "object_ref": "object",
                                        "num_interpolation_steps": invalid_value,
                                    }
                                }
                            }
                        }
                    )
                )
                with self.assertRaisesRegex(
                    ValueError, "num_interpolation_steps"
                ):
                    load_target_plan_reference(
                        root / "missing.hdf5", config_path
                    )

    def test_loads_nested_bimanual_config_and_stacked_datasets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.json"
            dataset_path = root / "dataset.hdf5"
            config_path.write_text(
                json.dumps(
                    {
                        "task": {
                            "task_spec": {
                                "left": {
                                    "reach": {
                                        "object_ref": "left_object",
                                        "num_interpolation_steps": 2,
                                    },
                                    "place": {"object_ref": "shared_object"},
                                },
                                "right": {
                                    "grasp": {"object_ref": "right_object"},
                                    "support": {"object_ref": "shared_object"},
                                },
                            }
                        }
                    }
                )
            )
            poses = np.repeat(np.eye(4)[None, None], 6, axis=0)
            poses = np.repeat(poses, 2, axis=1)
            with h5py.File(dataset_path, "w") as dataset:
                episode = dataset.create_group("data/demo_0")
                episode.create_dataset("actions", data=np.zeros((6, 14)))
                info = episode.create_group("datagen_info")
                info.create_dataset("target_pose", data=poses)
                info.create_dataset("eef_pose", data=poses)
                info.create_dataset("gripper_action", data=np.zeros((6, 2, 1)))
                objects = info.create_group("object_poses")
                for name in ("left_object", "right_object", "shared_object"):
                    objects.create_dataset(name, data=poses[:, 0])

            reference = load_target_plan_reference(dataset_path, config_path)

        self.assertEqual(reference.arm_names, ("left", "right"))
        self.assertEqual(reference.phase_sequences, ((0, 1), (2, 3)))
        self.assertEqual(reference.target_pose.shape, (6, 2, 4, 4))
        self.assertEqual(reference.gripper_action.shape, (6, 2, 1))
        self.assertEqual(
            tuple(phase.arm_index for phase in reference.phases), (0, 0, 1, 1)
        )
        self.assertEqual(
            tuple(phase.num_interpolation_steps for phase in reference.phases),
            (2, 5, 5, 5),
        )
        self.assertEqual(
            tuple(phase.num_fixed_steps for phase in reference.phases),
            (0, 0, 0, 0),
        )

    def test_loads_per_arm_hdf5_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.json"
            dataset_path = root / "dataset.hdf5"
            config_path.write_text(
                json.dumps(
                    {
                        "task": {
                            "task_spec": {
                                "left": {"phase": {"object_ref": "object"}},
                                "right": {"phase": {"object_ref": "object"}},
                            }
                        }
                    }
                )
            )
            poses = np.repeat(np.eye(4)[None], 3, axis=0)
            with h5py.File(dataset_path, "w") as dataset:
                episode = dataset.create_group("data/demo_0")
                episode.create_dataset("actions", data=np.zeros((3, 14)))
                info = episode.create_group("datagen_info")
                for dataset_name in ("target_pose", "eef_pose"):
                    group = info.create_group(dataset_name)
                    group.create_dataset("left", data=poses)
                    group.create_dataset("right", data=poses)
                grippers = info.create_group("gripper_action")
                grippers.create_dataset("left", data=np.zeros((3, 1)))
                grippers.create_dataset("right", data=np.ones((3, 1)))
                objects = info.create_group("object_poses")
                objects.create_dataset("object", data=poses)

            reference = load_target_plan_reference(dataset_path, config_path)

        np.testing.assert_array_equal(reference.gripper_action[:, 0], 0.0)
        np.testing.assert_array_equal(reference.gripper_action[:, 1], 1.0)


if __name__ == "__main__":
    unittest.main()
