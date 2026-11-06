"""Stateful one-step robosuite replay for learned phase target plans."""

import json

import h5py
import numpy as np
import robosuite.utils.transform_utils as T
from robomimic.utils.file_utils import get_env_metadata_from_dataset

import onedemo.backends.dexmimicgen.env_utils as MG_FileUtils
import onedemo.backends.dexmimicgen.env_utils as RobomimicUtils
from onedemo.backends.dexmimicgen.reference import (
    TargetPlanReference,
    load_target_plan_reference,
    phase_anchor_pose,
)
from onedemo.backends.dexmimicgen.policy_observation import (
    build_policy_observation,
    make_policy_observation_layout,
)
from onedemo.replay.target_plan import (
    PhaseTargetPlanBuffers,
    compute_target_plan_warp_targets,
)
from onedemo.backends.dexmimicgen.env_interfaces.base import make_interface


def _pose_matrix_to_wxyz(pose):
    quat_xyzw = T.mat2quat(np.asarray(pose)[:3, :3])
    return quat_xyzw[[3, 0, 1, 2]]


def _pose_matrix(position, quat_wxyz):
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 3] = np.asarray(position, dtype=np.float64).reshape(3)
    quat_wxyz = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    pose[:3, :3] = T.quat2mat(quat_wxyz[[1, 2, 3, 0]])
    return pose


def _interpolate_pose(start_pose, target_pose, fraction):
    """Interpolate a controller target with linear position and quaternion slerp."""
    fraction = float(fraction)
    start_pose = np.asarray(start_pose, dtype=np.float64)
    target_pose = np.asarray(target_pose, dtype=np.float64)
    position = (
        (1.0 - fraction) * start_pose[:3, 3]
        + fraction * target_pose[:3, 3]
    )
    start_quat = _pose_matrix_to_wxyz(start_pose)
    target_quat = _pose_matrix_to_wxyz(target_pose)
    dot = float(np.dot(start_quat, target_quat))
    if dot < 0.0:
        target_quat = -target_quat
        dot = -dot
    if dot > 1.0 - 1e-8:
        quat = (1.0 - fraction) * start_quat + fraction * target_quat
        quat /= np.linalg.norm(quat)
    else:
        angle = np.arccos(np.clip(dot, -1.0, 1.0))
        quat = (
            np.sin((1.0 - fraction) * angle) * start_quat
            + np.sin(fraction * angle) * target_quat
        ) / np.sin(angle)
    return _pose_matrix(position, quat)


def _pose_tracking_error(target_pose, actual_pose):
    """Return translational and shortest-path rotational target error."""
    target_pose = np.asarray(target_pose, dtype=np.float64)
    actual_pose = np.asarray(actual_pose, dtype=np.float64)
    position_error = float(
        np.linalg.norm(target_pose[:3, 3] - actual_pose[:3, 3])
    )
    target_quat = _pose_matrix_to_wxyz(target_pose)
    actual_quat = _pose_matrix_to_wxyz(actual_pose)
    quaternion_dot = abs(float(np.dot(target_quat, actual_quat)))
    orientation_error = float(
        2.0 * np.arccos(np.clip(quaternion_dot, -1.0, 1.0))
    )
    return position_error, orientation_error


def _signal_active(signals, signal_name):
    """Read task signals while tolerating the assembly config/interface aliases."""
    if signal_name is None:
        return False
    aliases = {
        "grasp_piece_1": "grasp_1",
        "grasp_piece_2": "grasp_2",
        "assemble_piece_1": "insert_1",
        "assemble_piece_2": "insert_2",
    }
    candidates = (str(signal_name), aliases.get(str(signal_name)))
    return any(name is not None and bool(signals.get(name, False)) for name in candidates)


class RobosuiteWarpReplayEnv(object):
    """Replay controller targets one step at a time under a held phase plan.

    The wrapper is intentionally single-environment. Parallel training can put
    one instance in each worker process. A normalized residual and anchor
    displacement are cached only when ``set_phase_target_plan`` is called; each
    subsequent ``step`` uses the held plan until the next phase boundary.
    """

    def __init__(
        self,
        env,
        env_interface,
        reference,
        transform_mode="identity",
        relative_actions=True,
        residual_pos_scale=0.03,
        residual_rot_scale=0.26,
        residual_rot_scale_xyz=None,
        phase_residual_scales=None,
        residual_scale_table=None,
        residual_frame="world",
        interpolate_from_last_target_pose=False,
        fixed_settle_steps=None,
        transition_interpolation_mode="last_target",
        transition_pos_step_size=0.01,
        transition_rot_step_size=np.deg2rad(5.0),
        transition_pos_tolerance=0.01,
        transition_rot_tolerance=np.deg2rad(5.0),
        transition_max_steps=50,
    ):
        if not isinstance(reference, TargetPlanReference):
            raise TypeError("reference must be a TargetPlanReference")
        if transform_mode != "identity":
            raise NotImplementedError(
                "RobosuiteWarpReplayEnv currently implements identity mode only"
            )
        self.env = env
        self.env_interface = env_interface
        self.reference = reference
        self.transform_mode = transform_mode
        self.relative_actions = bool(relative_actions)
        if residual_frame not in ("world", "anchor"):
            raise ValueError("residual_frame must be 'world' or 'anchor'")
        self.residual_frame = residual_frame
        if not isinstance(interpolate_from_last_target_pose, (bool, np.bool_)):
            raise ValueError(
                "interpolate_from_last_target_pose must be a boolean"
            )
        self.interpolate_from_last_target_pose = bool(
            interpolate_from_last_target_pose
        )
        if fixed_settle_steps is not None:
            if (
                isinstance(fixed_settle_steps, bool)
                or not isinstance(fixed_settle_steps, (int, np.integer))
                or fixed_settle_steps < 0
            ):
                raise ValueError("fixed_settle_steps must be non-negative integer")
            fixed_settle_steps = int(fixed_settle_steps)
        self.fixed_settle_steps = fixed_settle_steps
        if transition_interpolation_mode not in (
            "last_target",
            "current_tcp_feedback",
        ):
            raise ValueError("unknown transition_interpolation_mode")
        self.transition_interpolation_mode = transition_interpolation_mode
        for name, value in (
            ("transition_pos_step_size", transition_pos_step_size),
            ("transition_rot_step_size", transition_rot_step_size),
            ("transition_pos_tolerance", transition_pos_tolerance),
            ("transition_rot_tolerance", transition_rot_tolerance),
        ):
            if float(value) <= 0.0:
                raise ValueError("{} must be positive".format(name))
        if int(transition_max_steps) <= 0:
            raise ValueError("transition_max_steps must be positive")
        self.transition_pos_step_size = float(transition_pos_step_size)
        self.transition_rot_step_size = float(transition_rot_step_size)
        self.transition_pos_tolerance = float(transition_pos_tolerance)
        self.transition_rot_tolerance = float(transition_rot_tolerance)
        self.transition_max_steps = int(transition_max_steps)
        self.target_plan_buffers = PhaseTargetPlanBuffers(
            num_phases=len(reference.phases),
            residual_pos_scale=residual_pos_scale,
            residual_rot_scale=residual_rot_scale,
            residual_rot_scale_xyz=residual_rot_scale_xyz,
            phase_residual_scales=phase_residual_scales,
            residual_scale_table=residual_scale_table,
        )
        self.policy_observation_layout = make_policy_observation_layout(reference)
        self.phase_reference_displacement = np.zeros(
            (len(reference.phases), 3), dtype=np.float64
        )
        self.phase_live_anchor_pose = np.repeat(
            np.eye(4, dtype=np.float64)[None], len(reference.phases), axis=0
        )
        self.reference_cursor = 0
        self.current_phase_indices = np.full(
            reference.num_arms, -1, dtype=np.int64
        )
        self.current_transform_indices = np.full(
            reference.num_arms, -1, dtype=np.int64
        )
        self._transition_start_poses = np.repeat(
            np.eye(4, dtype=np.float64)[None], reference.num_arms, axis=0
        )
        self._transition_total_steps = np.zeros(
            reference.num_arms, dtype=np.int64
        )
        self._transition_interp_steps = np.zeros(
            reference.num_arms, dtype=np.int64
        )
        self._transition_fixed_steps = np.zeros(
            reference.num_arms, dtype=np.int64
        )
        self._transition_step_indices = np.zeros(
            reference.num_arms, dtype=np.int64
        )
        self._transition_elapsed_steps = np.zeros(
            reference.num_arms, dtype=np.int64
        )
        self.last_observation = None
        self.last_env_observation = None
        self.last_planned_target_pose = None
        self.last_action = None
        self._tracking_trace = []
        self._ever_subtask_signals = {}
        self._phase_end_tracking_errors = {}
        self._phase0_anchor_name = reference.phases[0].object_ref
        self._phase0_grasp_signal = reference.phases[0].subtask_term_signal
        self._phase0_anchor_initial_z = None
        self._phase0_anchor_max_lift = 0.0
        self._phase0_grasped_and_lifted = False
        self.episode_conditions = {}

    @property
    def trajectory_length(self):
        return self.reference.trajectory_length

    @property
    def num_arms(self):
        return self.reference.num_arms

    @property
    def current_phase(self):
        """Legacy single-arm phase index."""
        return int(self.current_phase_indices[0])

    @property
    def reference_done(self):
        return self.reference_cursor >= self.trajectory_length

    def reset(self, seed=None):
        if seed is not None:
            np.random.seed(int(seed))
        self.last_env_observation = self.env.reset()
        object_poses = self.env_interface.get_object_poses()
        get_conditions = getattr(self.env_interface, "get_episode_conditions", None)
        self.episode_conditions = (
            {} if get_conditions is None else {
                str(name): str(value) for name, value in get_conditions().items()
            }
        )
        self.reference_cursor = 0
        self.current_phase_indices.fill(-1)
        self.current_transform_indices.fill(-1)
        self._transition_start_poses[:] = np.eye(4, dtype=np.float64)
        self._transition_total_steps.fill(0)
        self._transition_interp_steps.fill(0)
        self._transition_fixed_steps.fill(0)
        self._transition_step_indices.fill(0)
        self._transition_elapsed_steps.fill(0)
        self.phase_reference_displacement.fill(0.0)
        self.phase_live_anchor_pose[:] = np.eye(4, dtype=np.float64)
        self.target_plan_buffers.reset()
        self.last_planned_target_pose = None
        self.last_action = None
        self._tracking_trace = []
        self._ever_subtask_signals = {}
        self._phase_end_tracking_errors = {}
        self._phase0_anchor_initial_z = None
        self._phase0_anchor_max_lift = 0.0
        self._phase0_grasped_and_lifted = False
        if self._phase0_anchor_name in object_poses:
            self._phase0_anchor_initial_z = float(
                np.asarray(object_poses[self._phase0_anchor_name])[2, 3]
            )
        self._update_episode_diagnostics(object_poses=object_poses)
        self.last_observation = self.policy_observation()
        return self.last_observation

    def set_nut_yaw_range(self, yaw_range=None):
        """Set Square reset yaw bounds, or restore the environment default."""
        setter = getattr(self.env_interface.env, "set_nut_yaw_range", None)
        if setter is None:
            if yaw_range is None:
                return
            raise RuntimeError(
                "yaw range overrides are only supported by environments with "
                "set_nut_yaw_range"
            )
        setter(yaw_range)

    def set_nut_yaw_ranges(self, yaw_ranges):
        setter = getattr(self.env_interface.env, "set_nut_yaw_ranges", None)
        if setter is None:
            raise RuntimeError(
                "yaw band sampling is only supported by environments with "
                "set_nut_yaw_ranges"
            )
        setter(yaw_ranges)

    def _update_episode_diagnostics(self, object_poses=None):
        signals = {}
        get_signals = getattr(self.env_interface, "get_subtask_term_signals", None)
        if get_signals is not None:
            signals = {
                str(name): bool(value)
                for name, value in get_signals().items()
            }
            for name, active in signals.items():
                self._ever_subtask_signals[name] = bool(
                    self._ever_subtask_signals.get(name, False) or active
                )
        if object_poses is None:
            object_poses = self.env_interface.get_object_poses()
        if (
            self._phase0_anchor_initial_z is not None
            and self._phase0_anchor_name in object_poses
        ):
            current_z = float(
                np.asarray(object_poses[self._phase0_anchor_name])[2, 3]
            )
            lift = max(0.0, current_z - self._phase0_anchor_initial_z)
            self._phase0_anchor_max_lift = max(
                self._phase0_anchor_max_lift, lift
            )
            grasped = _signal_active(signals, self._phase0_grasp_signal)
            if grasped and lift >= 0.03:
                self._phase0_grasped_and_lifted = True

    def episode_diagnostics(self):
        diagnostics = {
            "ever_{}".format(name): float(active)
            for name, active in self._ever_subtask_signals.items()
        }
        diagnostics["phase0_anchor_max_lift_m"] = float(
            self._phase0_anchor_max_lift
        )
        diagnostics["phase0_anchor_grasped_and_lifted_3cm"] = float(
            self._phase0_grasped_and_lifted
        )
        diagnostics.update(self._phase_end_tracking_errors)
        return diagnostics

    def tracking_trace(self):
        """Return per-simulator-step target and EEF tracking records."""
        return [dict(record) for record in self._tracking_trace]

    def _record_phase_end_tracking_error(
        self, phase_index, arm_index, target_pose=None
    ):
        """Record target-vs-EEF error once when an arm leaves a phase."""
        phase_index = int(phase_index)
        arm_index = int(arm_index)
        if target_pose is None:
            if self.last_planned_target_pose is None:
                return
            previous_targets = np.asarray(self.last_planned_target_pose)
            target_pose = (
                previous_targets
                if self.num_arms == 1
                else previous_targets[arm_index]
            )
        actual_pose = self._robot_eef_poses()[arm_index]
        position_error, orientation_error = _pose_tracking_error(
            target_pose, actual_pose
        )
        prefix = "phase_{}_arm_{}".format(phase_index, arm_index)
        self._phase_end_tracking_errors.setdefault(
            prefix + "_position_error_m", position_error
        )
        self._phase_end_tracking_errors.setdefault(
            prefix + "_orientation_error_rad", orientation_error
        )

    def reward_milestones(self):
        """Return monotonic Square-style milestones for option-level rewards."""
        milestones = {}
        if self._phase0_grasp_signal is not None:
            milestones[str(self._phase0_grasp_signal)] = bool(
                self._ever_subtask_signals.get(self._phase0_grasp_signal, False)
            )
        milestones["grasped_and_lifted_3cm"] = bool(
            self._phase0_grasped_and_lifted
        )
        return milestones

    @property
    def observation_dim(self):
        return self.policy_observation_layout.observation_dim

    def _robot_eef_poses(self):
        getter = getattr(self.env_interface, "get_robot_eef_poses", None)
        if getter is None:
            poses = np.asarray(self.env_interface.get_robot_eef_pose())[None]
        else:
            poses = np.asarray(getter())
            if poses.ndim == 2:
                poses = poses[None]
        if poses.shape != (self.num_arms, 4, 4):
            raise ValueError(
                "environment returned EEF poses with shape {}, expected {}".format(
                    poses.shape, (self.num_arms, 4, 4)
                )
            )
        return poses

    def _held_warps(self):
        held = np.zeros((self.num_arms, 7), dtype=np.float64)
        held[:, 3] = 1.0
        for arm_index, transform_index in enumerate(
            self.current_transform_indices
        ):
            if transform_index >= 0:
                held[arm_index, :3] = self.target_plan_buffers.xyz_offsets[
                    transform_index
                ]
                held[arm_index, 3:] = self.target_plan_buffers.warp_quats_wxyz[
                    transform_index
                ]
        return held

    def policy_observation(self, active_arm_mask=None):
        return build_policy_observation(
            reference=self.reference,
            layout=self.policy_observation_layout,
            reference_cursor=self.reference_cursor,
            current_eef_pose=self._robot_eef_poses(),
            live_object_poses=self.env_interface.get_object_poses(),
            current_phase_indices=self.current_phase_indices,
            held_warps=self._held_warps(),
            active_arm_mask=active_arm_mask,
            episode_conditions=self.episode_conditions,
        )

    def _phase_anchor_poses(self, phase_index):
        phase = self.reference.phases[phase_index]
        if phase.object_ref is None:
            raise ValueError(
                "identity target-plan phase {!r} has no object_ref".format(
                    phase.phase_name
                )
            )
        live_object_poses = self.env_interface.get_object_poses()
        live_object_ref = phase.live_object_ref(self.episode_conditions)
        if live_object_ref not in live_object_poses:
            raise KeyError(
                "live environment does not expose anchor {!r}".format(
                    live_object_ref
                )
            )
        live_anchor_pose = phase_anchor_pose(
            phase, live_object_poses[live_object_ref]
        )
        source_anchor_pose = phase_anchor_pose(
            phase,
            self.reference.object_poses[phase.object_ref][self.reference_cursor],
        )
        return live_anchor_pose, source_anchor_pose

    def set_phase_target_plan(
        self,
        phase_index,
        plan_action=None,
        arm_index=0,
        reference_end_index=None,
    ):
        """Begin the next phase and cache its anchor displacement/residual.

        ``plan_action`` is the normalized six-dimensional policy output
        ``[dx, dy, dz, rx, ry, rz]``. It is clamped and physically scaled by
        ``PhaseTargetPlanBuffers`` before being held for the phase.
        """
        # Accepted for compatibility with the shared rollout collector, which
        # controls Robosuite phase boundaries itself.
        del reference_end_index
        if self.reference_done:
            raise RuntimeError("cannot start a phase after the reference is done")
        arm_index = int(arm_index)
        arm_phases = self.reference.phases_for_arm(arm_index)
        phase_index = int(phase_index)
        expected_phase = int(self.current_phase_indices[arm_index]) + 1
        if phase_index != expected_phase:
            raise ValueError(
                "arm {} expected phase {}, got {}".format(
                    arm_index, expected_phase, phase_index
                )
            )
        if phase_index < 0 or phase_index >= len(arm_phases):
            raise IndexError("phase_index {} is out of range".format(phase_index))
        transform_index = arm_phases[phase_index].phase_index
        previous_phase_index = int(self.current_phase_indices[arm_index])
        if previous_phase_index >= 0:
            self._record_phase_end_tracking_error(
                arm_phases[previous_phase_index].phase_index, arm_index
            )
        live_anchor_pose, source_anchor_pose = self._phase_anchor_poses(
            transform_index
        )
        displacement = (
            np.asarray(live_anchor_pose)[:3, 3]
            - np.asarray(source_anchor_pose)[:3, 3]
        )
        self.phase_reference_displacement[transform_index] = displacement
        self.phase_live_anchor_pose[transform_index] = np.asarray(
            live_anchor_pose, dtype=np.float64
        )
        self.target_plan_buffers.set_phase_target_plan(
            phase_indices=[transform_index],
            plan_actions=None if plan_action is None else np.asarray(plan_action).reshape(1, 6),
        )
        self.current_phase_indices[arm_index] = phase_index
        self.current_transform_indices[arm_index] = transform_index
        phase_spec = arm_phases[phase_index]
        num_interpolation_steps = phase_spec.num_interpolation_steps
        num_fixed_steps = (
            phase_spec.num_fixed_steps
            if self.fixed_settle_steps is None
            else self.fixed_settle_steps
        )
        use_feedback_interpolation = (
            self.transition_interpolation_mode == "current_tcp_feedback"
        )
        if (
            self.interpolate_from_last_target_pose
            and previous_phase_index >= 0
            and self.last_planned_target_pose is not None
            and (
                use_feedback_interpolation
                or num_interpolation_steps > 0
                or num_fixed_steps > 0
            )
        ):
            if use_feedback_interpolation:
                start_pose = self._robot_eef_poses()[arm_index]
                target_pose = self._raw_target_poses()[arm_index]
                position_error, orientation_error = _pose_tracking_error(
                    target_pose, start_pose
                )
                interpolation_commands = max(
                    1,
                    int(np.ceil(position_error / self.transition_pos_step_size)),
                    int(np.ceil(orientation_error / self.transition_rot_step_size)),
                )
            else:
                previous_targets = np.asarray(self.last_planned_target_pose)
                start_pose = (
                    previous_targets
                    if self.num_arms == 1
                    else previous_targets[arm_index]
                )
                interpolation_commands = (
                    num_interpolation_steps + 1
                    if num_interpolation_steps > 0
                    else 1
                )
            self._transition_start_poses[arm_index] = start_pose
            self._transition_interp_steps[arm_index] = interpolation_commands
            self._transition_fixed_steps[arm_index] = num_fixed_steps
            self._transition_total_steps[arm_index] = (
                interpolation_commands + num_fixed_steps
            )
            self._transition_step_indices[arm_index] = 0
            self._transition_elapsed_steps[arm_index] = 0
        else:
            self._transition_total_steps[arm_index] = 0
            self._transition_interp_steps[arm_index] = 0
            self._transition_fixed_steps[arm_index] = 0
            self._transition_step_indices[arm_index] = 0
            self._transition_elapsed_steps[arm_index] = 0
        return displacement.copy()

    def _raw_target_poses(self):
        """Return warped targets without transition interpolation."""
        if np.any(self.current_transform_indices < 0):
            raise RuntimeError("set_phase_target_plan must be called before replay")
        if self.reference_done:
            raise RuntimeError("reference trajectory is complete")
        source_poses = self.reference.target_pose[self.reference_cursor]
        source_pos = source_poses[:, :3, 3]
        source_quat_wxyz = np.stack(
            [_pose_matrix_to_wxyz(pose) for pose in source_poses], axis=0
        )
        transform_indices = self.current_transform_indices
        target_pos, target_quat_wxyz = compute_target_plan_warp_targets(
            demo_wrist_pos=source_pos,
            demo_wrist_quat_wxyz=source_quat_wxyz,
            phase_indices=transform_indices,
            buffers=self.target_plan_buffers,
            transform_mode="identity",
            reference_displacement=self.phase_reference_displacement[transform_indices],
            residual_frame=self.residual_frame,
            residual_anchor_pos=self.phase_live_anchor_pose[
                transform_indices, :3, 3
            ],
            residual_anchor_quat_wxyz=np.stack(
                [
                    _pose_matrix_to_wxyz(self.phase_live_anchor_pose[index])
                    for index in transform_indices
                ],
                axis=0,
            ),
        )
        return np.stack(
            [
                _pose_matrix(target_pos[index], target_quat_wxyz[index])
                for index in range(self.num_arms)
            ],
            axis=0,
        )

    def planned_target_poses(self):
        """Return all warped targets for the shared reference timestep."""
        target_poses = self._raw_target_poses()
        active_transitions = self._transition_total_steps > 0
        transition_endpoint = False
        if np.any(active_transitions):
            if self.transition_interpolation_mode == "last_target":
                transition_endpoint = (
                    int(np.max(self._transition_step_indices[active_transitions]))
                    + 1
                    >= int(np.max(self._transition_total_steps[active_transitions]))
                )
            previous_targets = np.asarray(self.last_planned_target_pose)
            if self.num_arms == 1:
                previous_targets = previous_targets[None]
        for arm_index in range(self.num_arms):
            total_steps = int(self._transition_total_steps[arm_index])
            if total_steps <= 0:
                if np.any(active_transitions) and not transition_endpoint:
                    target_poses[arm_index] = previous_targets[arm_index]
                continue
            step_index = int(self._transition_step_indices[arm_index])
            interpolation_steps = int(self._transition_interp_steps[arm_index])
            if step_index < interpolation_steps:
                target_poses[arm_index] = _interpolate_pose(
                    self._transition_start_poses[arm_index],
                    target_poses[arm_index],
                    fraction=float(step_index + 1) / interpolation_steps,
                )
        return target_poses

    def planned_target_pose(self):
        """Legacy single-arm target accessor."""
        if self.num_arms != 1:
            raise RuntimeError("planned_target_pose is only valid for one arm")
        return self.planned_target_poses()[0]

    def step(self):
        """Execute one controller target, pausing the cursor for interpolation."""
        active_transitions = self._transition_total_steps > 0
        transition_step_indices = self._transition_step_indices.copy()
        transition_interp_steps = self._transition_interp_steps.copy()
        transition_elapsed_steps = self._transition_elapsed_steps.copy()
        transition_timed_out = np.zeros(self.num_arms, dtype=bool)
        transition_endpoint = False
        if np.any(active_transitions):
            if self.transition_interpolation_mode == "last_target":
                transition_endpoint = (
                    int(np.max(self._transition_step_indices[active_transitions]))
                    + 1
                    >= int(np.max(self._transition_total_steps[active_transitions]))
                )
        fixed_target_hold = active_transitions & (
            self._transition_step_indices >= self._transition_interp_steps
        )
        target_poses = self.planned_target_poses()
        before_eef_poses = self._robot_eef_poses()
        before_position_error = np.asarray(
            [
                _pose_tracking_error(target_poses[index], before_eef_poses[index])[0]
                for index in range(self.num_arms)
            ],
            dtype=np.float64,
        )
        gripper_actions = np.array(
            self.reference.gripper_action[self.reference_cursor], copy=True
        )
        if np.any(active_transitions) and not transition_endpoint:
            held_arm_mask = ~active_transitions
            if np.any(held_arm_mask):
                previous_index = max(0, self.reference_cursor - 1)
                gripper_actions[held_arm_mask] = self.reference.gripper_action[
                    previous_index, held_arm_mask
                ]
        compose = getattr(self.env_interface, "target_poses_to_action", None)
        if compose is not None:
            compose_kwargs = {} if self.relative_actions else {"relative": False}
            action = np.asarray(
                compose(target_poses, gripper_actions, **compose_kwargs),
                dtype=np.float64,
            ).reshape(-1)
        elif self.num_arms == 1:
            arm_action = np.asarray(
                self.env_interface.target_pose_to_action(
                    target_pose=target_poses[0]
                ),
                dtype=np.float64,
            ).reshape(-1)
            action = np.concatenate((arm_action, gripper_actions[0]), axis=0)
        else:
            raise RuntimeError(
                "bimanual replay requires env_interface.target_poses_to_action"
            )
        observation, reward, env_done, info = self.env.step(action)
        after_eef_poses = self._robot_eef_poses()
        after_errors = [
            _pose_tracking_error(target_poses[index], after_eef_poses[index])
            for index in range(self.num_arms)
        ]
        executed_reference_index = self.reference_cursor
        feedback_transition = (
            np.any(active_transitions)
            and self.transition_interpolation_mode == "current_tcp_feedback"
        )
        reference_advanced = not np.any(active_transitions) or transition_endpoint
        if feedback_transition:
            self._transition_elapsed_steps[active_transitions] += 1
            for arm_index in np.flatnonzero(active_transitions):
                step_index = int(self._transition_step_indices[arm_index])
                interpolation_steps = int(self._transition_interp_steps[arm_index])
                if step_index < interpolation_steps:
                    position_error, orientation_error = after_errors[arm_index]
                    reached_waypoint = (
                        position_error <= self.transition_pos_tolerance
                        and orientation_error <= self.transition_rot_tolerance
                    )
                    if reached_waypoint:
                        self._transition_step_indices[arm_index] += 1
                else:
                    self._transition_step_indices[arm_index] += 1
                if (
                    self._transition_elapsed_steps[arm_index]
                    >= self.transition_max_steps
                ):
                    transition_timed_out[arm_index] = True
                    self._transition_step_indices[arm_index] = (
                        self._transition_total_steps[arm_index]
                    )
            completed = active_transitions & (
                self._transition_step_indices >= self._transition_total_steps
            )
            self._transition_total_steps[completed] = 0
            self._transition_interp_steps[completed] = 0
            self._transition_fixed_steps[completed] = 0
            self._transition_step_indices[completed] = 0
            self._transition_elapsed_steps[completed] = 0
            reference_advanced = False
        elif np.any(active_transitions):
            self._transition_step_indices[active_transitions] += 1
            if transition_endpoint:
                self._transition_total_steps.fill(0)
                self._transition_interp_steps.fill(0)
                self._transition_fixed_steps.fill(0)
                self._transition_step_indices.fill(0)
                self._transition_elapsed_steps.fill(0)
        if reference_advanced:
            self.reference_cursor += 1
        self.last_env_observation = observation
        self._update_episode_diagnostics()
        self.last_observation = self.policy_observation()
        self.last_planned_target_pose = (
            target_poses[0] if self.num_arms == 1 else target_poses
        )
        if self.reference_done:
            for arm_index, phase_index in enumerate(self.current_phase_indices):
                if phase_index >= 0:
                    phase = self.reference.phases_for_arm(arm_index)[int(phase_index)]
                    self._record_phase_end_tracking_error(
                        phase.phase_index,
                        arm_index,
                        target_pose=target_poses[arm_index],
                    )
        self.last_action = action
        self._tracking_trace.append(
            {
                "reference_index": int(executed_reference_index),
                "reference_cursor_after": int(self.reference_cursor),
                "reference_advanced": bool(reference_advanced),
                "phase_indices": self.current_phase_indices.astype(int).tolist(),
                "interpolation_active": active_transitions.astype(bool).tolist(),
                "fixed_target_hold": fixed_target_hold.astype(bool).tolist(),
                "transition_waypoint_index": transition_step_indices.astype(
                    int
                ).tolist(),
                "transition_waypoint_count": transition_interp_steps.astype(
                    int
                ).tolist(),
                "transition_elapsed_steps": transition_elapsed_steps.astype(
                    int
                ).tolist(),
                "transition_timed_out": transition_timed_out.tolist(),
                "target_position": target_poses[:, :3, 3].tolist(),
                "actual_eef_position": after_eef_poses[:, :3, 3].tolist(),
                "position_error_m": [float(error[0]) for error in after_errors],
                "orientation_error_rad": [
                    float(error[1]) for error in after_errors
                ],
                "distance_before_m": before_position_error.tolist(),
                "distance_after_m": [float(error[0]) for error in after_errors],
                "tracking_progress_m": [
                    float(before_position_error[index] - after_errors[index][0])
                    for index in range(self.num_arms)
                ],
            }
        )
        info = {} if info is None else dict(info)
        info.update(
            {
                "reference_index": executed_reference_index,
                "reference_advanced": reference_advanced,
                "interpolation_active": bool(np.any(active_transitions)),
                "reference_done": self.reference_done,
                "phase_index": self.current_phase,
                "phase_indices": self.current_phase_indices.copy(),
                "demo_key": self.reference.demo_key,
                "planned_target_pose": self.last_planned_target_pose.copy(),
                "controller_action": action.copy(),
                "env_done": bool(env_done),
                "env_observation": observation,
            }
        )
        return self.last_observation, reward, self.reference_done, info

    def step_direct_reference(self):
        """Execute the selected source target at the current source timestep.

        This bypasses phase plans, anchor displacement, interpolation, and
        residual warping. It is the direct-replay baseline for source-demo NN.
        """
        if self.reference_done:
            raise RuntimeError("reference trajectory is complete")
        target_poses = np.asarray(
            self.reference.target_pose[self.reference_cursor], dtype=np.float64
        )
        gripper_actions = np.asarray(
            self.reference.gripper_action[self.reference_cursor], dtype=np.float64
        )
        compose = getattr(self.env_interface, "target_poses_to_action", None)
        if compose is not None:
            compose_kwargs = {} if self.relative_actions else {"relative": False}
            action = np.asarray(
                compose(target_poses, gripper_actions, **compose_kwargs),
                dtype=np.float64,
            ).reshape(-1)
        elif self.num_arms == 1:
            arm_action = np.asarray(
                self.env_interface.target_pose_to_action(target_pose=target_poses[0]),
                dtype=np.float64,
            ).reshape(-1)
            action = np.concatenate((arm_action, gripper_actions[0]), axis=0)
        else:
            raise RuntimeError(
                "bimanual direct replay requires env_interface.target_poses_to_action"
            )
        observation, reward, env_done, info = self.env.step(action)
        executed_reference_index = self.reference_cursor
        self.reference_cursor += 1
        self.last_env_observation = observation
        self.last_planned_target_pose = target_poses.copy()
        self.last_action = action.copy()
        self._update_episode_diagnostics()
        self.last_observation = None if self.reference_done else self.policy_observation()
        info = {} if info is None else dict(info)
        info.update({
            "reference_index": executed_reference_index,
            "reference_advanced": True,
            "reference_done": self.reference_done,
            "demo_key": self.reference.demo_key,
            "planned_target_pose": target_poses.copy(),
            "controller_action": action.copy(),
            "env_done": bool(env_done),
            "env_observation": observation,
            "direct_reference_replay": True,
        })
        return self.last_observation, reward, self.reference_done, info

    def terminal_success(self):
        success = self.env.is_success()
        if isinstance(success, dict):
            if "task" not in success:
                raise KeyError("env.is_success() did not return a 'task' metric")
            success = success["task"]
        return bool(success)

    def close(self):
        close = getattr(self.env, "close", None)
        if close is None:
            close = getattr(getattr(self.env, "base_env", None), "close", None)
        if close is not None:
            close()


def make_robosuite_warp_replay_env(
    dataset_path,
    config_path,
    demo_key="demo_0",
    render=False,
    render_offscreen=False,
    camera_names=None,
    camera_height=84,
    camera_width=84,
    use_image_obs=False,
    residual_pos_scale=0.03,
    residual_rot_scale=0.26,
    residual_rot_scale_xyz=None,
    phase_residual_scales=None,
    residual_scale_table=None,
    residual_frame="world",
    interpolate_from_last_target_pose=None,
    fixed_settle_steps=None,
    transition_interpolation_mode="last_target",
    transition_pos_step_size=0.01,
    transition_rot_step_size=np.deg2rad(5.0),
    transition_pos_tolerance=0.01,
    transition_rot_tolerance=np.deg2rad(5.0),
    transition_max_steps=50,
):
    """Construct a replay wrapper using dataset controller metadata."""
    reference = load_target_plan_reference(
        dataset_path=dataset_path, config_path=config_path, demo_key=demo_key
    )
    with h5py.File(reference.dataset_path, "r") as dataset:
        action_dict = dataset["data/{}/action_dict".format(reference.demo_key)]
        has_absolute_actions = any(name.endswith("_abs_pos") for name in action_dict)
        has_relative_actions = any(name.endswith("_rel_pos") for name in action_dict)
    if has_absolute_actions == has_relative_actions:
        raise ValueError(
            "could not uniquely determine absolute versus relative action representation"
        )
    env_meta = get_env_metadata_from_dataset(dataset_path=reference.dataset_path)
    with open(reference.config_path, "r") as config_file:
        config = json.load(config_file)
    if interpolate_from_last_target_pose is None:
        interpolate_from_last_target_pose = config.get("experiment", {}).get(
            "generation", {}
        ).get("interpolate_from_last_target_pose", False)
    if not isinstance(interpolate_from_last_target_pose, (bool, np.bool_)):
        raise ValueError(
            "interpolate_from_last_target_pose must be a boolean"
        )
    task_config = config.get("experiment", {}).get("task", {})
    env = RobomimicUtils.create_env(
        env_meta=env_meta,
        env_name=task_config.get("name"),
        robot=task_config.get("robot"),
        gripper=task_config.get("gripper"),
        env_meta_update_kwargs=task_config.get("env_meta_update_kwargs", {}),
        camera_names=[] if camera_names is None else camera_names,
        camera_height=camera_height,
        camera_width=camera_width,
        render=render,
        render_offscreen=render_offscreen,
        use_image_obs=use_image_obs,
        use_depth_obs=False,
    )
    interface_name, interface_type = MG_FileUtils.get_env_interface_info_from_dataset(
        dataset_path=reference.dataset_path,
        demo_keys=[reference.demo_key],
    )
    if task_config.get("interface") is not None:
        interface_name = task_config["interface"]
    if task_config.get("interface_type") is not None:
        interface_type = task_config["interface_type"]
    env_interface = make_interface(
        name=interface_name,
        interface_type=interface_type,
        env=env.base_env,
    )
    return RobosuiteWarpReplayEnv(
        env=env,
        env_interface=env_interface,
        reference=reference,
        transform_mode="identity",
        relative_actions=has_relative_actions,
        residual_pos_scale=residual_pos_scale,
        residual_rot_scale=residual_rot_scale,
        residual_rot_scale_xyz=residual_rot_scale_xyz,
        phase_residual_scales=phase_residual_scales,
        residual_scale_table=residual_scale_table,
        residual_frame=residual_frame,
        interpolate_from_last_target_pose=interpolate_from_last_target_pose,
        fixed_settle_steps=fixed_settle_steps,
        transition_interpolation_mode=transition_interpolation_mode,
        transition_pos_step_size=transition_pos_step_size,
        transition_rot_step_size=transition_rot_step_size,
        transition_pos_tolerance=transition_pos_tolerance,
        transition_rot_tolerance=transition_rot_tolerance,
        transition_max_steps=transition_max_steps,
    )
