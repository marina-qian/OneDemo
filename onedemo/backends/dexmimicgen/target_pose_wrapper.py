# Copyright (c) 2021 Stanford Vision and Learning Lab
# SPDX-License-Identifier: MIT; see ROBOMIMIC_LICENSE.
# Adapted from the demo_aug robomimic target-pose patch.

import numpy as np
from robomimic.envs.wrappers import EnvWrapper

class TargetPoseActionWrapper(EnvWrapper):
    """Convert absolute Cartesian policy targets to native robosuite actions."""

    def __init__(self, env, controller_input_type="delta"):
        super(TargetPoseActionWrapper, self).__init__(env=env)
        self._warn_double_wrap()
        if controller_input_type not in ("delta", "absolute"):
            raise ValueError(
                "controller_input_type must be 'delta' or 'absolute', got {!r}".format(
                    controller_input_type
                )
            )
        try:
            from onedemo.backends.dexmimicgen.env_interfaces.robosuite import RobosuiteInterface
        except ImportError as exc:
            raise ImportError(
                "target-pose rollout requires OneDemo installed"
            ) from exc

        robomimic_env = env.unwrapped if hasattr(env, "unwrapped") else env
        robosuite_env = getattr(robomimic_env, "env", None)
        if robosuite_env is None:
            raise TypeError(
                "TargetPoseActionWrapper requires a robomimic EnvRobosuite"
            )
        self.target_interface = RobosuiteInterface(robosuite_env)
        partitions = self.target_interface._arm_action_partitions()
        self.gripper_dims = tuple(
            gripper_slice.stop - gripper_slice.start
            for _, gripper_slice in partitions
        )
        if not self.gripper_dims or len(set(self.gripper_dims)) != 1:
            raise ValueError(
                "target-pose rollout requires equally sized arm grippers, got {}".format(
                    self.gripper_dims
                )
            )
        self.relative = controller_input_type == "delta"
        self.controller_input_type = controller_input_type

    @staticmethod
    def decode_target_action(action, gripper_dims):
        """Decode ``[pos, axis-angle, gripper]`` once per arm."""
        from robosuite.utils import transform_utils as T

        action = np.asarray(action).reshape(-1)
        expected_dim = sum(6 + int(dim) for dim in gripper_dims)
        if action.shape[0] != expected_dim:
            raise ValueError(
                "expected target action dimension {}, got {}".format(
                    expected_dim, action.shape[0]
                )
            )
        target_poses = []
        gripper_actions = []
        cursor = 0
        for gripper_dim in gripper_dims:
            pose_action = action[cursor:cursor + 6]
            cursor += 6
            gripper_action = action[cursor:cursor + gripper_dim]
            cursor += gripper_dim

            target_pose = np.eye(4, dtype=action.dtype)
            target_pose[:3, :3] = T.quat2mat(T.axisangle2quat(pose_action[3:6]))
            target_pose[:3, 3] = pose_action[:3]
            target_poses.append(target_pose)
            gripper_actions.append(gripper_action)
        return np.stack(target_poses, axis=0), np.stack(gripper_actions, axis=0)

    def step(self, action):
        target_poses, gripper_actions = self.decode_target_action(
            action, self.gripper_dims
        )
        native_action = self.target_interface.target_poses_to_action(
            target_poses,
            gripper_actions,
            relative=self.relative,
        )
        return self.env.step(native_action)

    def _to_string(self):
        return "controller_input_type={}".format(self.controller_input_type)
