import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from onedemo.backends.dexmimicgen.trajectory_dataset import (
    GeneratedEpisode,
    ReplayEpisodeRecorder,
    RobomimicDatasetWriter,
    action_dict_from_actions,
    merge_dataset_shards,
    target_dict_from_poses,
)


class _State:
    def __init__(self, value):
        self.value = value

    def flatten(self):
        return np.asarray([self.value, self.value + 0.5])


class _Sim:
    def __init__(self):
        self.value = 0.0

    def get_state(self):
        return _State(self.value)


class _Env:
    def __init__(self):
        self.base_env = SimpleNamespace(sim=_Sim())

    def get_state(self):
        return {"model": "<mujoco/>", "states": np.zeros(2)}


class _Interface:
    @staticmethod
    def action_to_gripper_actions(action):
        action = np.asarray(action)
        return np.stack((action[6:12], action[18:24]), axis=0)


class TrajectoryDatasetTest(unittest.TestCase):

    def test_recorder_preserves_scalar_observations_as_length_one_features(self):
        replay = SimpleNamespace(
            env=_Env(),
            last_env_observation={"object": np.asarray(2.0)},
            last_action=None,
        )
        recorder = ReplayEpisodeRecorder(["object"])
        recorder(replay)

        replay.last_action = np.asarray([0.0])
        replay.last_env_observation = {"object": np.asarray(1.0)}
        recorder(replay)

        self.assertEqual(recorder.episode().observations["object"].shape, (1, 1))

    def test_recorder_pairs_pre_action_states_and_observations(self):
        env = _Env()
        replay = SimpleNamespace(
            env=env,
            last_env_observation={"camera_image": np.asarray([0], dtype=np.uint8)},
            last_action=None,
        )
        recorder = ReplayEpisodeRecorder(("camera_image",))
        recorder(replay)

        env.base_env.sim.value = 1.0
        replay.last_action = np.arange(24, dtype=np.float64)
        replay.last_env_observation = {"camera_image": np.asarray([1], dtype=np.uint8)}
        recorder(replay)

        env.base_env.sim.value = 2.0
        replay.last_action = np.arange(24, dtype=np.float64) + 1
        replay.last_env_observation = {"camera_image": np.asarray([2], dtype=np.uint8)}
        recorder(replay)
        episode = recorder.episode()

        np.testing.assert_array_equal(episode.states[:, 0], [0.0, 1.0])
        np.testing.assert_array_equal(episode.observations["camera_image"][:, 0], [0, 1])
        np.testing.assert_array_equal(episode.actions[:, 0], [0.0, 1.0])

    def test_recorder_uses_declared_defaults_for_missing_observations(self):
        env = _Env()
        replay = SimpleNamespace(
            env=env,
            last_env_observation={"state": np.asarray([1.0])},
            last_action=None,
        )
        recorder = ReplayEpisodeRecorder(
            ("state", "legacy_zero"),
            observation_defaults={"legacy_zero": np.zeros(3)},
        )
        recorder(replay)

        replay.last_action = np.zeros(14)
        replay.last_env_observation = {"state": np.asarray([2.0])}
        recorder(replay)
        episode = recorder.episode()

        np.testing.assert_array_equal(
            episode.observations["legacy_zero"], np.zeros((1, 3))
        )

    def test_recorder_stores_aligned_controller_targets(self):
        env = _Env()
        eef_poses = np.repeat(np.eye(4)[None], 2, axis=0)
        replay = SimpleNamespace(
            env=env,
            env_interface=_Interface(),
            last_env_observation={"state": np.asarray([0.0])},
            last_action=None,
            last_planned_target_pose=None,
            _robot_eef_poses=lambda: eef_poses.copy(),
        )
        recorder = ReplayEpisodeRecorder(
            ("state",), record_datagen_info=True
        )
        recorder(replay)

        target_poses = eef_poses.copy()
        target_poses[:, 0, 3] = [0.1, 0.2]
        replay.last_action = np.arange(24, dtype=np.float64)
        replay.last_planned_target_pose = target_poses
        replay.last_env_observation = {"state": np.asarray([1.0])}
        recorder(replay)
        episode = recorder.episode()

        np.testing.assert_array_equal(episode.target_poses[0], target_poses)
        np.testing.assert_array_equal(episode.eef_poses[0], eef_poses)
        np.testing.assert_array_equal(
            episode.gripper_actions[0],
            np.stack((np.arange(6, 12), np.arange(18, 24)), axis=0),
        )

    def test_recorder_rejects_missing_observation_without_default(self):
        replay = SimpleNamespace(
            env=_Env(),
            last_env_observation={"state": np.asarray([1.0])},
            last_action=None,
        )
        recorder = ReplayEpisodeRecorder(("state", "dynamic"))
        with self.assertRaises(KeyError):
            recorder(replay)

    def test_action_dictionary_uses_bimanual_partitions(self):
        actions = np.arange(48, dtype=np.float64).reshape(2, 24) / 100.0
        result = action_dict_from_actions(actions)
        np.testing.assert_allclose(result["right_rel_pos"], actions[:, 0:3])
        np.testing.assert_allclose(result["right_gripper"], actions[:, 6:12])
        np.testing.assert_allclose(result["left_rel_pos"], actions[:, 12:15])
        np.testing.assert_allclose(result["left_gripper"], actions[:, 18:24])
        self.assertEqual(result["right_rel_rot_6d"].shape, (2, 6))
        self.assertEqual(result["left_rel_rot_6d"].shape, (2, 6))

    def test_action_dictionary_supports_single_dof_panda_grippers(self):
        actions = np.arange(28, dtype=np.float64).reshape(2, 14) / 100.0
        result = action_dict_from_actions(actions)
        np.testing.assert_allclose(result["right_rel_pos"], actions[:, 0:3])
        np.testing.assert_allclose(result["right_gripper"], actions[:, 6:7])
        np.testing.assert_allclose(result["left_rel_pos"], actions[:, 7:10])
        np.testing.assert_allclose(result["left_gripper"], actions[:, 13:14])

    def test_action_dictionary_supports_absolute_whole_body_layout(self):
        actions = np.arange(48, dtype=np.float64).reshape(2, 24) / 100.0
        result = action_dict_from_actions(
            actions, layout="whole_body", representation="absolute"
        )
        np.testing.assert_allclose(result["right_abs_pos"], actions[:, 0:3])
        np.testing.assert_allclose(result["left_abs_pos"], actions[:, 6:9])
        np.testing.assert_allclose(result["right_gripper"], actions[:, 12:18])
        np.testing.assert_allclose(result["left_gripper"], actions[:, 18:24])
        self.assertEqual(result["right_abs_rot_6d"].shape, (2, 6))
        self.assertEqual(result["left_abs_rot_6d"].shape, (2, 6))

    def test_target_dictionary_uses_absolute_pose_targets(self):
        target_poses = np.repeat(np.eye(4)[None, None], 6, axis=0).reshape(
            3, 2, 4, 4
        )
        target_poses[:, 0, :3, 3] = [0.1, 0.2, 0.3]
        target_poses[:, 1, :3, 3] = [-0.1, -0.2, -0.3]
        grippers = np.arange(12, dtype=np.float64).reshape(3, 2, 2)

        result = target_dict_from_poses(target_poses, grippers)

        np.testing.assert_allclose(
            result["right_abs_pos"], np.tile([0.1, 0.2, 0.3], (3, 1))
        )
        np.testing.assert_allclose(
            result["left_abs_pos"], np.tile([-0.1, -0.2, -0.3], (3, 1))
        )
        np.testing.assert_allclose(
            result["right_abs_rot_6d"], np.tile([1, 0, 0, 0, 1, 0], (3, 1))
        )
        np.testing.assert_array_equal(result["left_gripper"], grippers[:, 1])

    def test_writer_and_merge_preserve_schema_and_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            shards = []
            for shard_index in range(2):
                path = directory / "shard_{}.hdf5".format(shard_index)
                shards.append(path)
                with RobomimicDatasetWriter(path, env_args='{"env": "test"}') as writer:
                    episode = GeneratedEpisode(
                        actions=np.zeros((2 + shard_index, 24)),
                        states=np.zeros((2 + shard_index, 3)),
                        observations={
                            "agentview_image": np.zeros(
                                (2 + shard_index, 4, 4, 3), dtype=np.uint8
                            )
                        },
                        model_file="<mujoco/>",
                        target_poses=np.repeat(
                            np.eye(4)[None, None],
                            (2 + shard_index) * 2,
                            axis=0,
                        ).reshape(2 + shard_index, 2, 4, 4),
                        eef_poses=np.repeat(
                            np.eye(4)[None, None],
                            (2 + shard_index) * 2,
                            axis=0,
                        ).reshape(2 + shard_index, 2, 4, 4),
                        gripper_actions=np.zeros(
                            (2 + shard_index, 2, 6)
                        ),
                    )
                    writer.add_episode(episode)

            output = directory / "merged.hdf5"
            count, total = merge_dataset_shards(shards, output)
            self.assertEqual((count, total), (2, 5))
            with h5py.File(output, "r") as dataset:
                self.assertEqual(sorted(dataset["data"].keys()), ["demo_0", "demo_1"])
                self.assertEqual(dataset["data"].attrs["total"], 5)
                self.assertEqual(
                    dataset["data/demo_1/action_dict/left_gripper"].shape, (3, 6)
                )
                self.assertEqual(
                    dataset["data/demo_0/obs/agentview_image"].compression, "gzip"
                )
                self.assertEqual(
                    dataset["data/demo_1/datagen_info/target_pose"].shape,
                    (3, 2, 4, 4),
                )
                self.assertEqual(
                    dataset["data/demo_1/target_dict/right_abs_rot_6d"].shape,
                    (3, 6),
                )
                self.assertEqual(
                    dataset["data/demo_1/target_dict"].attrs["layout"],
                    "right_then_left",
                )


if __name__ == "__main__":
    unittest.main()
