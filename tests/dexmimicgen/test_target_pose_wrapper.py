import unittest

import numpy as np

from onedemo.backends.dexmimicgen.target_pose_wrapper import TargetPoseActionWrapper


class _Interface:
    def __init__(self):
        self.call = None

    def target_poses_to_action(self, target_poses, gripper_actions, relative):
        self.call = (target_poses, gripper_actions, relative)
        return np.asarray([9.0, 8.0])


class _Env:
    def __init__(self):
        self.action = None

    def step(self, action):
        self.action = action
        return "stepped"


class TargetPoseActionWrapperTest(unittest.TestCase):
    def test_decode_uses_arm_major_pose_then_gripper_layout(self):
        action = np.asarray(
            [0.1, 0.2, 0.3, 0, 0, 0, 0.7,
             -0.1, -0.2, -0.3, 0, 0, 0, -0.7]
        )

        target_poses, grippers = TargetPoseActionWrapper.decode_target_action(
            action, (1, 1)
        )

        np.testing.assert_allclose(target_poses[:, :3, 3], action[[0, 7]][:, None] * np.asarray([[1, 2, 3], [1, 2, 3]]))
        np.testing.assert_allclose(
            target_poses[:, :3, :3], np.repeat(np.eye(3)[None], 2, axis=0)
        )
        np.testing.assert_allclose(grippers[:, 0], [0.7, -0.7])

    def test_step_converts_targets_before_stepping_environment(self):
        wrapper = object.__new__(TargetPoseActionWrapper)
        wrapper.env = _Env()
        wrapper.target_interface = _Interface()
        wrapper.gripper_dims = (1, 1)
        wrapper.relative = True

        result = wrapper.step(np.zeros(14))

        self.assertEqual(result, "stepped")
        np.testing.assert_array_equal(wrapper.env.action, [9.0, 8.0])
        self.assertTrue(wrapper.target_interface.call[2])


if __name__ == "__main__":
    unittest.main()
