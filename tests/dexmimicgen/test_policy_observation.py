import unittest

import numpy as np

from onedemo.backends.dexmimicgen.reference import PhaseReferenceSpec, TargetPlanReference
from onedemo.backends.dexmimicgen.policy_observation import (
    MULTI_ARM_OBSERVATION_LAYOUT_VERSION,
    OBSERVATION_LAYOUT_VERSION,
    build_policy_observation,
    make_policy_observation_layout,
)


def _poses(positions):
    poses = np.repeat(np.eye(4)[None], len(positions), axis=0)
    poses[:, :3, 3] = np.asarray(positions)
    return poses


class PolicyObservationTest(unittest.TestCase):
    def test_single_arm_layout_and_features(self):
        phases = (
            PhaseReferenceSpec(0, "reach", "object_a", "reach_done"),
            PhaseReferenceSpec(1, "place", "object_b", None),
        )
        reference = TargetPlanReference(
            dataset_path="dataset.hdf5",
            config_path="config.json",
            demo_key="demo_0",
            target_pose=_poses([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
            eef_pose=_poses([[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]]),
            gripper_action=np.zeros((2, 1)),
            object_poses={
                "object_a": _poses([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
                "object_b": _poses([[3.0, 0.0, 0.0], [3.1, 0.0, 0.0]]),
            },
            phases=phases,
            trajectory_length=2,
        )
        layout = make_policy_observation_layout(reference)
        observation = build_policy_observation(
            reference=reference,
            layout=layout,
            reference_cursor=1,
            current_eef_pose=_poses([[4.0, 0.0, 0.0]])[0],
            live_object_poses={
                "object_a": _poses([[5.0, 0.0, 0.0]])[0],
                "object_b": _poses([[6.0, 0.0, 0.0]])[0],
            },
        )

        self.assertEqual(layout.version, OBSERVATION_LAYOUT_VERSION)
        self.assertEqual(layout.observation_dim, 73)
        np.testing.assert_allclose(
            observation[layout.slice("current_eef_pose")].reshape(3, 4)[:, 3],
            [4.0, 0.0, 0.0],
        )
        np.testing.assert_allclose(
            observation[layout.slice("reference_target_pose")]
            .reshape(3, 4)[:, 3],
            [2.0, 0.0, 0.0],
        )
        self.assertEqual(
            observation[layout.slice("reference_progress")].item(), 1.0
        )

    def test_bimanual_state_is_arm_ordered(self):
        target_pose = np.stack(
            (
                _poses([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
                _poses([[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]]),
            ),
            axis=1,
        )
        phases = (
            PhaseReferenceSpec(
                0, "left", "left_object", None, arm_index=0, arm_name="left"
            ),
            PhaseReferenceSpec(
                1, "right", "right_object", None, arm_index=1, arm_name="right"
            ),
        )
        reference = TargetPlanReference(
            dataset_path="dataset.hdf5",
            config_path="config.json",
            demo_key="demo_0",
            target_pose=target_pose,
            eef_pose=target_pose,
            gripper_action=np.zeros((2, 2, 1)),
            object_poses={
                "left_object": _poses([[0.0, 0.0, 0.0]] * 2),
                "right_object": _poses([[0.0, 0.0, 0.0]] * 2),
            },
            phases=phases,
            trajectory_length=2,
            arm_names=("left", "right"),
        )
        layout = make_policy_observation_layout(reference)
        held_warps = np.asarray(
            [[0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0],
             [0.4, 0.5, 0.6, 0.0, 1.0, 0.0, 0.0]],
            dtype=np.float32,
        )
        observation = build_policy_observation(
            reference=reference,
            layout=layout,
            reference_cursor=0,
            current_eef_pose=np.repeat(np.eye(4)[None], 2, axis=0),
            live_object_poses={
                "left_object": np.eye(4),
                "right_object": np.eye(4),
            },
            current_phase_indices=[0, 0],
            held_warps=held_warps,
            active_arm_mask=[True, False],
        )

        self.assertEqual(layout.version, MULTI_ARM_OBSERVATION_LAYOUT_VERSION)
        self.assertEqual(layout.arm_names, ("left", "right"))
        np.testing.assert_array_equal(
            observation[layout.slice("arm_0_left_held_warp")], held_warps[0]
        )
        np.testing.assert_array_equal(
            observation[layout.slice("arm_1_right_held_warp")], held_warps[1]
        )
        np.testing.assert_array_equal(
            observation[layout.slice("active_arm_mask")], [1.0, 0.0]
        )

    def test_missing_live_anchor_is_rejected(self):
        phase = PhaseReferenceSpec(0, "reach", "object", None)
        reference = TargetPlanReference(
            dataset_path="dataset.hdf5",
            config_path="config.json",
            demo_key="demo_0",
            target_pose=_poses([[0.0, 0.0, 0.0]]),
            eef_pose=_poses([[0.0, 0.0, 0.0]]),
            gripper_action=np.zeros((1, 1)),
            object_poses={"object": _poses([[0.0, 0.0, 0.0]])},
            phases=(phase,),
            trajectory_length=1,
        )
        with self.assertRaises(KeyError):
            build_policy_observation(
                reference,
                make_policy_observation_layout(reference),
                reference_cursor=0,
                current_eef_pose=np.eye(4),
                live_object_poses={},
            )

    def test_conditional_live_anchor_preserves_reference_anchor(self):
        phase = PhaseReferenceSpec(
            0,
            "place",
            "blue_box",
            None,
            live_object_ref_condition="can_color",
            live_object_ref_cases=(("red", "red_box"), ("blue", "blue_box")),
        )
        reference = TargetPlanReference(
            dataset_path="dataset.hdf5",
            config_path="config.json",
            demo_key="demo_0",
            target_pose=_poses([[0.0, 0.0, 0.0]]),
            eef_pose=_poses([[0.0, 0.0, 0.0]]),
            gripper_action=np.zeros((1, 1)),
            object_poses={"blue_box": _poses([[2.0, 0.0, 0.0]])},
            phases=(phase,),
            trajectory_length=1,
        )
        layout = make_policy_observation_layout(reference)
        observation = build_policy_observation(
            reference,
            layout,
            reference_cursor=0,
            current_eef_pose=np.eye(4),
            live_object_poses={
                "red_box": _poses([[1.0, 0.0, 0.0]])[0],
                "blue_box": _poses([[9.0, 0.0, 0.0]])[0],
            },
            episode_conditions={"can_color": "red"},
        )

        np.testing.assert_allclose(
            observation[layout.slice("phase_0_live_anchor_pose")]
            .reshape(3, 4)[:, 3],
            [1.0, 0.0, 0.0],
        )
        np.testing.assert_allclose(
            observation[layout.slice("phase_0_reference_anchor_pose")]
            .reshape(3, 4)[:, 3],
            [2.0, 0.0, 0.0],
        )


if __name__ == "__main__":
    unittest.main()
