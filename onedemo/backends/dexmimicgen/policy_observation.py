"""Stable manager-observation layout for target-plan replay."""

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from onedemo.backends.dexmimicgen.reference import TargetPlanReference, phase_anchor_pose


OBSERVATION_LAYOUT_VERSION = "target_plan_pose_3x4_v1"
MULTI_ARM_OBSERVATION_LAYOUT_VERSION = "target_plan_multi_arm_v1"


def _pose_features(pose, name):
    pose = np.asarray(pose, dtype=np.float32)
    if pose.shape != (4, 4):
        raise ValueError("{} must have shape (4, 4), got {}".format(name, pose.shape))
    # Row-major [R | xyz], excluding the constant homogeneous bottom row.
    return pose[:3, :4].reshape(-1)


@dataclass(frozen=True)
class PolicyObservationLayout:
    """Checkpoint-relevant feature order and slices."""

    version: str
    arm_names: Tuple[str, ...]
    phase_names: Tuple[str, ...]
    phase_object_refs: Tuple[str, ...]
    phase_arm_indices: Tuple[int, ...]
    feature_slices: Dict[str, Tuple[int, int]]
    observation_dim: int

    def slice(self, feature_name):
        start, end = self.feature_slices[feature_name]
        return slice(start, end)

    def checkpoint_metadata(self):
        return {
            "observation_layout_version": self.version,
            "arm_names": self.arm_names,
            "phase_names": self.phase_names,
            "phase_object_refs": self.phase_object_refs,
            "phase_arm_indices": self.phase_arm_indices,
            "feature_slices": dict(self.feature_slices),
            "observation_dim": self.observation_dim,
        }


def make_policy_observation_layout(reference):
    if not isinstance(reference, TargetPlanReference):
        raise TypeError("reference must be a TargetPlanReference")
    object_refs = tuple(phase.object_ref for phase in reference.phases)
    if any(object_ref is None for object_ref in object_refs):
        raise ValueError("every target-plan phase needs an object_ref")
    feature_slices = {}
    cursor = 0

    def add(name, width):
        nonlocal cursor
        feature_slices[name] = (cursor, cursor + width)
        cursor += width

    if reference.num_arms == 1:
        add("current_eef_pose", 12)
        add("reference_target_pose", 12)
    else:
        for arm_index, arm_name in enumerate(reference.arm_names):
            prefix = "arm_{}_{}".format(arm_index, arm_name)
            add(prefix + "_current_eef_pose", 12)
            add(prefix + "_reference_target_pose", 12)
    for phase_index in range(len(reference.phases)):
        add("phase_{}_live_anchor_pose".format(phase_index), 12)
        add("phase_{}_reference_anchor_pose".format(phase_index), 12)
    if reference.num_arms > 1:
        add("current_phase_indices", reference.num_arms)
        for arm_index, arm_name in enumerate(reference.arm_names):
            add("arm_{}_{}_held_warp".format(arm_index, arm_name), 7)
        add("active_arm_mask", reference.num_arms)
    add("reference_progress", 1)
    return PolicyObservationLayout(
        version=(
            OBSERVATION_LAYOUT_VERSION
            if reference.num_arms == 1
            else MULTI_ARM_OBSERVATION_LAYOUT_VERSION
        ),
        arm_names=reference.arm_names,
        phase_names=tuple(phase.phase_name for phase in reference.phases),
        phase_object_refs=object_refs,
        phase_arm_indices=tuple(phase.arm_index for phase in reference.phases),
        feature_slices=feature_slices,
        observation_dim=cursor,
    )


def build_policy_observation(
    reference,
    layout,
    reference_cursor,
    current_eef_pose,
    live_object_poses,
    current_phase_indices=None,
    held_warps=None,
    active_arm_mask=None,
    episode_conditions=None,
):
    """Build the manager observation at the current reference boundary."""
    if not isinstance(reference, TargetPlanReference):
        raise TypeError("reference must be a TargetPlanReference")
    if not isinstance(layout, PolicyObservationLayout):
        raise TypeError("layout must be a PolicyObservationLayout")
    reference_cursor = int(reference_cursor)
    reference_index = int(
        np.clip(reference_cursor, 0, reference.trajectory_length - 1)
    )
    current_eef_pose = np.asarray(current_eef_pose)
    if current_eef_pose.ndim == 2:
        current_eef_pose = current_eef_pose[None]
    if current_eef_pose.shape != (reference.num_arms, 4, 4):
        raise ValueError(
            "current_eef_pose must have shape [A, 4, 4], got {}".format(
                current_eef_pose.shape
            )
        )
    features = []
    for arm_index in range(reference.num_arms):
        features.extend(
            [
                _pose_features(
                    current_eef_pose[arm_index],
                    "arm {} current_eef_pose".format(arm_index),
                ),
                _pose_features(
                    reference.target_pose_for_arm(reference_index, arm_index),
                    "arm {} reference_target_pose".format(arm_index),
                ),
            ]
        )
    episode_conditions = {} if episode_conditions is None else episode_conditions
    for phase_index, phase in enumerate(reference.phases):
        live_object_ref = phase.live_object_ref(episode_conditions)
        if live_object_ref not in live_object_poses:
            raise KeyError(
                "live environment does not expose phase {} anchor {!r}".format(
                    phase_index, live_object_ref
                )
            )
        features.append(
            _pose_features(
                phase_anchor_pose(phase, live_object_poses[live_object_ref]),
                "phase_{}_live_anchor_pose".format(phase_index),
            )
        )
        features.append(
            _pose_features(
                phase_anchor_pose(
                    phase, reference.object_poses[phase.object_ref][reference_index]
                ),
                "phase_{}_reference_anchor_pose".format(phase_index),
            )
        )
    if reference.num_arms > 1:
        if current_phase_indices is None:
            current_phase_indices = np.full(reference.num_arms, -1, dtype=np.int64)
        current_phase_indices = np.asarray(
            current_phase_indices, dtype=np.float32
        ).reshape(reference.num_arms)
        normalized_phases = np.empty(reference.num_arms, dtype=np.float32)
        for arm_index in range(reference.num_arms):
            denominator = max(1, len(reference.phases_for_arm(arm_index)) - 1)
            normalized_phases[arm_index] = (
                current_phase_indices[arm_index] / float(denominator)
            )
        features.append(normalized_phases)
        if held_warps is None:
            held_warps = np.zeros((reference.num_arms, 7), dtype=np.float32)
            held_warps[:, 3] = 1.0
        held_warps = np.asarray(held_warps, dtype=np.float32)
        if held_warps.shape != (reference.num_arms, 7):
            raise ValueError("held_warps must have shape [A, 7]")
        features.extend(held_warps[arm_index] for arm_index in range(reference.num_arms))
        if active_arm_mask is None:
            active_arm_mask = np.zeros(reference.num_arms, dtype=np.float32)
        features.append(
            np.asarray(active_arm_mask, dtype=np.float32).reshape(reference.num_arms)
        )
    progress = np.asarray(
        [
            min(reference_cursor, reference.trajectory_length - 1)
            / float(max(1, reference.trajectory_length - 1))
        ],
        dtype=np.float32,
    )
    features.append(progress)
    observation = np.concatenate(features).astype(np.float32, copy=False)
    if observation.shape != (layout.observation_dim,):
        raise RuntimeError(
            "observation layout expected {}, got {}".format(
                layout.observation_dim, observation.shape
            )
        )
    return observation
