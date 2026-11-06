import unittest

import numpy as np

from onedemo.backends.dexmimicgen.reference import PhaseReferenceSpec, TargetPlanReference
from onedemo.backends.dexmimicgen.replay import RobosuiteWarpReplayEnv


def _poses(positions):
    value = np.repeat(np.eye(4)[None], len(positions), axis=0)
    value[:, :3, 3] = np.asarray(positions)
    return value


def _pose(position, yaw=0.0):
    value = np.eye(4)
    value[:3, 3] = np.asarray(position)
    cosine = np.cos(yaw)
    sine = np.sin(yaw)
    value[:3, :3] = np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
    )
    return value


class _FakeEnv(object):
    def __init__(self):
        self.steps = 0
        self.actions = []

    def reset(self):
        self.steps = 0
        self.actions = []
        return {"state": np.asarray([0.0])}

    def step(self, action):
        self.actions.append(np.asarray(action))
        self.steps += 1
        return {"state": np.asarray([self.steps])}, float(self.steps), False, {}

    def is_success(self):
        return {"task": self.steps >= 2}


class _FakeInterface(object):
    def __init__(self):
        self.live_poses = {
            "object_a": _poses([[0.5, 0.0, 0.0]])[0],
            "object_b": _poses([[2.0, 0.0, 0.0]])[0],
        }
        self.targets = []

    def get_object_poses(self):
        return self.live_poses

    def get_robot_eef_pose(self):
        return _poses([[0.25, 0.0, 1.0]])[0]

    def target_pose_to_action(self, target_pose):
        self.targets.append(np.asarray(target_pose))
        return np.concatenate((target_pose[:3, 3], np.zeros(3)))


class _FakeBimanualInterface(object):
    def __init__(self):
        self.live_poses = {
            "left_object": np.eye(4),
            "right_object": np.eye(4),
        }
        self.composed_targets = []

    def get_object_poses(self):
        return self.live_poses

    def get_robot_eef_poses(self):
        return np.repeat(np.eye(4)[None], 2, axis=0)

    def target_poses_to_action(self, target_poses, gripper_actions):
        target_poses = np.asarray(target_poses)
        gripper_actions = np.asarray(gripper_actions)
        self.composed_targets.append(target_poses.copy())
        return np.asarray(
            [
                target_poses[0, 0, 3],
                gripper_actions[0, 0],
                target_poses[1, 0, 3],
                gripper_actions[1, 0],
            ]
        )


class RobosuiteWarpReplayEnvTest(unittest.TestCase):
    def setUp(self):
        phases = (
            PhaseReferenceSpec(0, "phase_0", "object_a", "signal"),
            PhaseReferenceSpec(1, "phase_1", "object_b", None),
        )
        self.reference = TargetPlanReference(
            dataset_path="dataset.hdf5",
            config_path="config.json",
            demo_key="demo_0",
            target_pose=_poses([[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
            eef_pose=_poses([[0.9, 0.0, 0.0], [2.9, 0.0, 0.0]]),
            gripper_action=np.asarray([[-1.0], [1.0]]),
            object_poses={
                "object_a": _poses([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                "object_b": _poses([[1.0, 0.0, 0.0], [1.5, 0.0, 0.0]]),
            },
            phases=phases,
            trajectory_length=2,
        )
        self.env = _FakeEnv()
        self.interface = _FakeInterface()
        self.replay = RobosuiteWarpReplayEnv(
            self.env, self.interface, self.reference
        )

    def test_phase_boundary_displacement_and_controller_conversion(self):
        observation = self.replay.reset()
        self.assertEqual(observation.shape, (73,))
        self.assertEqual(self.replay.observation_dim, 73)
        layout = self.replay.policy_observation_layout
        np.testing.assert_allclose(
            observation[layout.slice("current_eef_pose")].reshape(3, 4)[:, 3],
            [0.25, 0.0, 1.0],
        )
        self.assertEqual(observation[layout.slice("reference_progress")][0], 0.0)
        displacement = self.replay.set_phase_target_plan(0, None)
        np.testing.assert_allclose(displacement, [0.5, 0.0, 0.0])
        _, reward, done, info = self.replay.step()
        self.assertEqual(reward, 1.0)
        self.assertFalse(done)
        self.assertEqual(_.shape, (73,))
        self.assertEqual(
            _[layout.slice("reference_progress")][0], 1.0
        )
        np.testing.assert_allclose(
            info["planned_target_pose"][:3, 3], [1.5, 0.0, 0.0]
        )
        np.testing.assert_allclose(
            info["controller_action"], [1.5, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
        )

        displacement = self.replay.set_phase_target_plan(
            1, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        )
        np.testing.assert_allclose(displacement, [0.5, 0.0, 0.0])
        _, _, done, info = self.replay.step()
        self.assertTrue(done)
        # Source target 3.0 + anchor displacement 0.5 + residual 0.03.
        np.testing.assert_allclose(
            info["planned_target_pose"][:3, 3], [3.53, 0.0, 0.0]
        )
        self.assertTrue(self.replay.terminal_success())
        diagnostics = self.replay.episode_diagnostics()
        self.assertIn("phase_0_arm_0_position_error_m", diagnostics)
        self.assertIn("phase_1_arm_0_position_error_m", diagnostics)

    def test_phase_order_and_uninitialized_step_are_rejected(self):
        self.replay.reset()
        with self.assertRaises(RuntimeError):
            self.replay.step()
        with self.assertRaises(ValueError):
            self.replay.set_phase_target_plan(1, None)

    def test_bimanual_step_holds_inactive_arm_warp_and_action_order(self):
        target_pose = np.stack(
            (
                _poses([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
                _poses([[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]]),
            ),
            axis=1,
        )
        phases = (
            PhaseReferenceSpec(
                0, "left_0", "left_object", None, arm_index=0, arm_name="left"
            ),
            PhaseReferenceSpec(
                1, "left_1", "left_object", None, arm_index=0, arm_name="left"
            ),
            PhaseReferenceSpec(
                2, "right_0", "right_object", None, arm_index=1, arm_name="right"
            ),
        )
        reference = TargetPlanReference(
            dataset_path="dataset.hdf5",
            config_path="config.json",
            demo_key="demo_0",
            target_pose=target_pose,
            eef_pose=target_pose,
            gripper_action=np.asarray(
                [[[-1.0], [1.0]], [[-0.5], [0.5]]]
            ),
            object_poses={
                "left_object": _poses([[0.0, 0.0, 0.0]] * 2),
                "right_object": _poses([[0.0, 0.0, 0.0]] * 2),
            },
            phases=phases,
            trajectory_length=2,
            arm_names=("left", "right"),
        )
        env = _FakeEnv()
        interface = _FakeBimanualInterface()
        replay = RobosuiteWarpReplayEnv(env, interface, reference)
        replay.reset()
        replay.set_phase_target_plan(
            0,
            [1.0, 0, 0, 0, 0, 0],
            arm_index=0,
            reference_end_index=1,
        )
        replay.set_phase_target_plan(0, [-1.0, 0, 0, 0, 0, 0], arm_index=1)

        _, _, done, first_info = replay.step()

        self.assertFalse(done)
        np.testing.assert_allclose(
            first_info["planned_target_pose"][:, 0, 3], [1.03, 9.97]
        )
        np.testing.assert_allclose(
            first_info["controller_action"], [1.03, -1.0, 9.97, 1.0]
        )
        right_transform = replay.current_transform_indices[1]
        right_warp = replay._held_warps()[1].copy()

        replay.set_phase_target_plan(1, [-1.0, 0, 0, 0, 0, 0], arm_index=0)
        self.assertEqual(replay.current_phase_indices.tolist(), [1, 0])
        self.assertEqual(replay.current_transform_indices[1], right_transform)
        np.testing.assert_allclose(replay._held_warps()[1], right_warp)
        _, _, done, second_info = replay.step()

        self.assertTrue(done)
        np.testing.assert_allclose(
            second_info["planned_target_pose"][:, 0, 3], [1.97, 19.97]
        )
        np.testing.assert_allclose(
            second_info["controller_action"], [1.97, -0.5, 19.97, 0.5]
        )
        self.assertEqual(
            [info[0, 0, 3] for info in interface.composed_targets],
            [1.03, 1.97],
        )

    def test_phase_transition_interpolates_only_transitioning_arm(self):
        target_pose = np.asarray(
            [
                [_pose([1.0, 0.0, 0.0]), _pose([10.0, 0.0, 0.0])],
                [
                    _pose([4.0, 0.0, 0.0], yaw=np.pi),
                    _pose([20.0, 0.0, 0.0]),
                ],
                [
                    _pose([5.0, 0.0, 0.0], yaw=np.pi),
                    _pose([30.0, 0.0, 0.0]),
                ],
            ]
        )
        phases = (
            PhaseReferenceSpec(
                0, "left_0", "left_object", None, arm_index=0, arm_name="left"
            ),
            PhaseReferenceSpec(
                1,
                "left_1",
                "left_object",
                None,
                arm_index=0,
                arm_name="left",
                num_interpolation_steps=1,
            ),
            PhaseReferenceSpec(
                2, "right_0", "right_object", None, arm_index=1, arm_name="right"
            ),
        )
        reference = TargetPlanReference(
            dataset_path="dataset.hdf5",
            config_path="config.json",
            demo_key="demo_0",
            target_pose=target_pose,
            eef_pose=target_pose,
            gripper_action=np.zeros((3, 2, 1)),
            object_poses={
                "left_object": _poses([[0.0, 0.0, 0.0]] * 3),
                "right_object": _poses([[0.0, 0.0, 0.0]] * 3),
            },
            phases=phases,
            trajectory_length=3,
            arm_names=("left", "right"),
        )
        replay = RobosuiteWarpReplayEnv(
            _FakeEnv(),
            _FakeBimanualInterface(),
            reference,
            interpolate_from_last_target_pose=True,
        )
        replay.reset()
        replay.set_phase_target_plan(0, arm_index=0)
        replay.set_phase_target_plan(0, arm_index=1)
        replay.step()

        replay.set_phase_target_plan(1, arm_index=0)
        self.assertEqual(replay.reference_cursor, 1)
        first_transition_target = replay.planned_target_poses()
        np.testing.assert_allclose(
            first_transition_target[:, 0, 3], [2.5, 10.0], atol=1e-7
        )
        np.testing.assert_allclose(
            first_transition_target[0, :3, :3],
            _pose([0.0, 0.0, 0.0], yaw=np.pi / 2.0)[:3, :3],
            atol=1e-7,
        )
        _, _, done, interpolation_info = replay.step()
        self.assertFalse(done)
        self.assertFalse(interpolation_info["reference_advanced"])
        self.assertEqual(replay.reference_cursor, 1)

        endpoint_target = replay.planned_target_poses()
        np.testing.assert_allclose(endpoint_target[:, 0, 3], [4.0, 20.0])
        _, _, done, endpoint_info = replay.step()
        self.assertFalse(done)
        self.assertTrue(endpoint_info["reference_advanced"])
        self.assertEqual(replay.reference_cursor, 2)

        np.testing.assert_allclose(
            replay.planned_target_poses()[:, 0, 3], [5.0, 30.0]
        )

    def test_default_interpolation_adds_five_execution_steps(self):
        replay = RobosuiteWarpReplayEnv(
            _FakeEnv(),
            _FakeInterface(),
            self.reference,
            interpolate_from_last_target_pose=True,
        )
        replay.reset()
        replay.set_phase_target_plan(0)
        replay.step()
        replay.set_phase_target_plan(1)

        for _ in range(5):
            _, _, done, info = replay.step()
            self.assertFalse(done)
            self.assertFalse(info["reference_advanced"])
            self.assertEqual(replay.reference_cursor, 1)

        np.testing.assert_allclose(
            replay.planned_target_pose()[:3, 3], [3.5, 0.0, 0.0]
        )
        _, _, done, info = replay.step()
        self.assertTrue(done)
        self.assertTrue(info["reference_advanced"])
        self.assertEqual(replay.env.steps, 7)

    def test_fixed_settle_steps_hold_endpoint_before_cursor_advance(self):
        replay = RobosuiteWarpReplayEnv(
            _FakeEnv(),
            _FakeInterface(),
            self.reference,
            interpolate_from_last_target_pose=True,
            fixed_settle_steps=2,
        )
        replay.reset()
        replay.set_phase_target_plan(0)
        replay.step()
        replay.set_phase_target_plan(1)

        for _ in range(5):
            replay.step()
            self.assertEqual(replay.reference_cursor, 1)
        # The sixth command reaches the new phase endpoint.
        replay.step()
        self.assertEqual(replay.reference_cursor, 1)
        np.testing.assert_allclose(
            replay.last_planned_target_pose[:3, 3], [3.5, 0.0, 0.0]
        )
        # Two fixed endpoint commands follow before cursor 60 advances.
        replay.step()
        self.assertEqual(replay.reference_cursor, 1)
        replay.step()
        self.assertEqual(replay.reference_cursor, 2)

    def test_tcp_feedback_repeats_unreached_waypoint_until_timeout(self):
        replay = RobosuiteWarpReplayEnv(
            _FakeEnv(),
            _FakeInterface(),
            self.reference,
            interpolate_from_last_target_pose=True,
            transition_interpolation_mode="current_tcp_feedback",
            transition_pos_step_size=1.0,
            transition_pos_tolerance=0.01,
            transition_max_steps=1,
        )
        replay.reset()
        replay.set_phase_target_plan(0)
        replay.step()
        replay.set_phase_target_plan(1)

        self.assertEqual(replay._transition_interp_steps[0], 4)
        np.testing.assert_allclose(
            replay.planned_target_pose()[:3, 3], [1.0625, 0.0, 0.75]
        )
        _, _, done, info = replay.step()
        self.assertFalse(done)
        self.assertFalse(info["reference_advanced"])
        self.assertEqual(replay.reference_cursor, 1)
        self.assertFalse(np.any(replay._transition_total_steps))
        self.assertTrue(replay.tracking_trace()[-1]["transition_timed_out"][0])

    def test_interpolation_can_be_disabled(self):
        self.replay.reset()
        self.replay.set_phase_target_plan(0)
        self.replay.step()
        self.replay.set_phase_target_plan(1)

        np.testing.assert_allclose(
            self.replay.planned_target_pose()[:3, 3], [3.5, 0.0, 0.0]
        )

if __name__ == "__main__":
    unittest.main()
