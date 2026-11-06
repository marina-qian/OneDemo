"""Load one demonstration and its target-plan phase program."""

import json
import os
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

import h5py
import numpy as np


@dataclass(frozen=True)
class PhaseReferenceSpec:
    """Ordered phase metadata parsed from a MimicGen task JSON."""

    phase_index: int
    phase_name: str
    object_ref: Optional[str]
    subtask_term_signal: Optional[str]
    object_ref_offset: Tuple[float, ...] = tuple(np.eye(4).reshape(-1))
    arm_index: int = 0
    arm_name: str = "arm0"
    num_interpolation_steps: int = 5
    num_fixed_steps: int = 0
    live_object_ref_condition: Optional[str] = None
    live_object_ref_cases: Tuple[Tuple[str, str], ...] = ()

    def live_object_ref(self, episode_conditions: Mapping[str, str]):
        """Resolve the live anchor while retaining ``object_ref`` for the demo."""
        if self.live_object_ref_condition is None:
            return self.object_ref
        condition = self.live_object_ref_condition
        if condition not in episode_conditions:
            raise KeyError(
                "episode does not expose object-ref condition {!r}".format(condition)
            )
        value = str(episode_conditions[condition])
        cases = dict(self.live_object_ref_cases)
        if value not in cases:
            raise KeyError(
                "condition {!r} value {!r} has no object-ref case".format(
                    condition, value
                )
            )
        return cases[value]


def phase_anchor_pose(phase, object_pose):
    """Resolve a phase's task-relevant anchor from its stored object pose."""
    object_pose = np.asarray(object_pose, dtype=np.float64)
    if object_pose.shape != (4, 4):
        raise ValueError("object_pose must have shape (4, 4)")
    offset = np.asarray(phase.object_ref_offset, dtype=np.float64).reshape(4, 4)
    return object_pose.dot(offset)


@dataclass(frozen=True)
class TargetPlanReference:
    """Controller targets and phase anchors for one source demonstration."""

    dataset_path: str
    config_path: str
    demo_key: str
    target_pose: np.ndarray
    eef_pose: np.ndarray
    gripper_action: np.ndarray
    object_poses: Dict[str, np.ndarray]
    phases: Tuple[PhaseReferenceSpec, ...]
    trajectory_length: int
    arm_names: Tuple[str, ...] = ()

    def __post_init__(self):
        target_pose = np.asarray(self.target_pose)
        eef_pose = np.asarray(self.eef_pose)
        gripper_action = np.asarray(self.gripper_action)
        if target_pose.ndim == 3:
            target_pose = target_pose[:, None]
        if eef_pose.ndim == 3:
            eef_pose = eef_pose[:, None]
        if gripper_action.ndim == 2:
            gripper_action = gripper_action[:, None]
        expected_pose_shape = (self.trajectory_length, target_pose.shape[1], 4, 4)
        if target_pose.shape != expected_pose_shape:
            raise ValueError(
                "target_pose must have shape [T, A, 4, 4], got {}".format(
                    target_pose.shape
                )
            )
        if eef_pose.shape != expected_pose_shape:
            raise ValueError(
                "eef_pose must have shape {}, got {}".format(
                    expected_pose_shape, eef_pose.shape
                )
            )
        if (
            gripper_action.ndim != 3
            or gripper_action.shape[0] != self.trajectory_length
            or gripper_action.shape[1] != target_pose.shape[1]
        ):
            raise ValueError(
                "gripper_action must have shape [T, A, G], got {}".format(
                    gripper_action.shape
                )
            )
        arm_names = tuple(self.arm_names)
        if not arm_names:
            arm_names = tuple(
                "arm{}".format(index) for index in range(target_pose.shape[1])
            )
        if len(arm_names) != target_pose.shape[1] or len(set(arm_names)) != len(
            arm_names
        ):
            raise ValueError("arm_names must contain one unique name per arm")
        if not self.phases:
            raise ValueError("reference must contain at least one phase")
        phase_indices = [phase.phase_index for phase in self.phases]
        if phase_indices != list(range(len(self.phases))):
            raise ValueError("phase indices must be contiguous global indices")
        if any(
            phase.arm_index < 0 or phase.arm_index >= len(arm_names)
            for phase in self.phases
        ):
            raise ValueError("phase arm indices must refer to arm_names")
        for arm_index in range(len(arm_names)):
            arm_phases = [
                phase for phase in self.phases if phase.arm_index == arm_index
            ]
            if not arm_phases:
                raise ValueError("arm {} has no phases".format(arm_names[arm_index]))
            if any(phase.arm_name != arm_names[arm_index] for phase in arm_phases):
                raise ValueError("phase arm names do not match arm_names")
        object.__setattr__(self, "target_pose", target_pose)
        object.__setattr__(self, "eef_pose", eef_pose)
        object.__setattr__(self, "gripper_action", gripper_action)
        object.__setattr__(self, "arm_names", arm_names)

    @property
    def num_arms(self):
        return len(self.arm_names)

    @property
    def num_transforms(self):
        return len(self.phases)

    def phases_for_arm(self, arm_index):
        arm_index = int(arm_index)
        if arm_index < 0 or arm_index >= self.num_arms:
            raise IndexError("arm_index {} is out of range".format(arm_index))
        return tuple(
            phase for phase in self.phases if phase.arm_index == arm_index
        )

    def target_pose_for_arm(self, reference_index, arm_index):
        return self.target_pose[int(reference_index), int(arm_index)]

    def eef_pose_for_arm(self, reference_index, arm_index):
        return self.eef_pose[int(reference_index), int(arm_index)]

    def gripper_action_for_arm(self, reference_index, arm_index):
        return self.gripper_action[int(reference_index), int(arm_index)]

    @property
    def phase_object_refs(self):
        return tuple(phase.object_ref for phase in self.phases)

    @property
    def phase_sequence(self):
        """Flattened arm-major transform sequence."""
        return tuple(phase.phase_index for phase in self.phases)

    @property
    def phase_sequences(self):
        return tuple(
            tuple(phase.phase_index for phase in self.phases_for_arm(arm_index))
            for arm_index in range(self.num_arms)
        )


def _expanded_path(path):
    return os.path.abspath(os.path.expandvars(os.path.expanduser(str(path))))


def _normalize_demo_key(demo_key):
    if isinstance(demo_key, (int, np.integer)):
        return "demo_{}".format(int(demo_key))
    demo_key = str(demo_key)
    return demo_key if demo_key.startswith("demo_") else "demo_{}".format(demo_key)


def _load_phase_specs(config_path):
    with open(config_path, "r") as config_file:
        config = json.load(config_file)
    try:
        task_spec = config["task"]["task_spec"]
    except KeyError as exc:
        raise ValueError(
            "{} does not contain task.task_spec".format(config_path)
        ) from exc
    if not isinstance(task_spec, dict) or not task_spec:
        raise ValueError("task.task_spec must be a non-empty object")

    def is_phase_config(value):
        return isinstance(value, dict) and (
            "object_ref" in value or "subtask_term_signal" in value
        )

    if all(is_phase_config(value) for value in task_spec.values()):
        explicit_arms = [phase.get("arm") for phase in task_spec.values()]
        if any(arm is not None for arm in explicit_arms):
            if any(arm is None for arm in explicit_arms):
                raise ValueError("every flat phase must specify arm when any phase does")
            arm_names = tuple(dict.fromkeys(str(arm) for arm in explicit_arms))
            arm_specs = tuple(
                (
                    arm_name,
                    tuple(
                        (phase_name, phase)
                        for phase_name, phase in task_spec.items()
                        if str(phase["arm"]) == arm_name
                    ),
                )
                for arm_name in arm_names
            )
        else:
            arm_names = ("arm0",)
            arm_specs = (("arm0", tuple(task_spec.items())),)
    else:
        arm_names = tuple(str(name) for name in task_spec)
        arm_specs = []
        for arm_name, phases_for_arm in task_spec.items():
            if not isinstance(phases_for_arm, dict) or not phases_for_arm:
                raise ValueError("arm {!r} must contain phases".format(arm_name))
            if not all(is_phase_config(value) for value in phases_for_arm.values()):
                raise ValueError("arm {!r} contains an invalid phase".format(arm_name))
            arm_specs.append((str(arm_name), tuple(phases_for_arm.items())))
        arm_specs = tuple(arm_specs)

    phases = []
    for arm_index, (arm_name, phases_for_arm) in enumerate(arm_specs):
        for phase_name, phase in phases_for_arm:
            phase_index = len(phases)
            phases.append(
                _make_phase_spec(
                    phase_index=phase_index,
                    phase_name=phase_name,
                    phase=phase,
                    arm_index=arm_index,
                    arm_name=arm_name,
                )
            )
    return tuple(arm_names), tuple(phases)


def load_phase_program(config_path):
    """Load stable arm names and global per-arm phase ID sequences."""

    arm_names, phases = load_phase_specs(config_path)
    phase_sequences = tuple(
        tuple(
            phase.phase_index
            for phase in phases
            if phase.arm_index == arm_index
        )
        for arm_index in range(len(arm_names))
    )
    return arm_names, phase_sequences


def load_phase_specs(config_path):
    """Load the ordered phase specs used by target-plan observations."""

    return _load_phase_specs(_expanded_path(config_path))


def _make_phase_spec(phase_index, phase_name, phase, arm_index, arm_name):
    if not isinstance(phase, dict):
        raise ValueError("phase {!r} must be a JSON object".format(phase_name))
    object_ref = phase.get("object_ref")
    if object_ref is not None:
        object_ref = str(object_ref)
        if not object_ref:
            raise ValueError("phase {!r} has an empty object_ref".format(phase_name))
    live_object_ref = phase.get("live_object_ref")
    live_object_ref_condition = None
    live_object_ref_cases = ()
    if live_object_ref is not None:
        if not isinstance(live_object_ref, dict):
            raise ValueError(
                "phase {!r} live_object_ref must be an object".format(phase_name)
            )
        live_object_ref_condition = live_object_ref.get("condition")
        cases = live_object_ref.get("cases")
        if not isinstance(live_object_ref_condition, str) or not live_object_ref_condition:
            raise ValueError(
                "phase {!r} live_object_ref needs a non-empty condition".format(
                    phase_name
                )
            )
        if not isinstance(cases, dict) or not cases:
            raise ValueError(
                "phase {!r} live_object_ref needs non-empty cases".format(phase_name)
            )
        if not all(
            isinstance(key, str) and key and isinstance(value, str) and value
            for key, value in cases.items()
        ):
            raise ValueError(
                "phase {!r} live_object_ref cases must map strings to strings".format(
                    phase_name
                )
            )
        live_object_ref_cases = tuple((key, value) for key, value in cases.items())
    num_interpolation_steps = phase.get("num_interpolation_steps", 5)
    if (
        isinstance(num_interpolation_steps, bool)
        or not isinstance(num_interpolation_steps, (int, np.integer))
        or num_interpolation_steps < 0
    ):
        raise ValueError(
            "phase {!r} num_interpolation_steps must be a non-negative integer".format(
                phase_name
            )
        )
    num_fixed_steps = phase.get("num_fixed_steps", 0)
    if (
        isinstance(num_fixed_steps, bool)
        or not isinstance(num_fixed_steps, (int, np.integer))
        or num_fixed_steps < 0
    ):
        raise ValueError(
            "phase {!r} num_fixed_steps must be a non-negative integer".format(
                phase_name
            )
        )
    offset_config = phase.get("object_ref_offset")
    offset_pose = np.eye(4, dtype=np.float64)
    if offset_config is not None:
        if not isinstance(offset_config, dict):
            raise ValueError(
                "phase {!r} object_ref_offset must be an object".format(
                    phase_name
                )
            )
        position = np.asarray(
            offset_config.get("position", [0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        quaternion = np.asarray(
            offset_config.get("quaternion", [1.0, 0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        if position.shape != (3,) or quaternion.shape != (4,):
            raise ValueError(
                "phase {!r} object_ref_offset needs position[3] and quaternion[4]".format(
                    phase_name
                )
            )
        norm = np.linalg.norm(quaternion)
        if norm < 1e-8:
            raise ValueError(
                "phase {!r} object_ref_offset quaternion is zero".format(
                    phase_name
                )
            )
        w, x, y, z = quaternion / norm
        offset_pose[:3, :3] = np.asarray(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
        offset_pose[:3, 3] = position
    return PhaseReferenceSpec(
        phase_index=phase_index,
        phase_name=str(phase_name),
        object_ref=object_ref,
        subtask_term_signal=phase.get("subtask_term_signal"),
        object_ref_offset=tuple(offset_pose.reshape(-1)),
        arm_index=arm_index,
        arm_name=arm_name,
        num_interpolation_steps=int(num_interpolation_steps),
        num_fixed_steps=int(num_fixed_steps),
        live_object_ref_condition=live_object_ref_condition,
        live_object_ref_cases=live_object_ref_cases,
    )


def _read_pose_dataset(group, name, trajectory_length, arm_names=None):
    if name not in group:
        raise KeyError("datagen_info is missing {!r}".format(name))
    node = group[name]
    if isinstance(node, h5py.Group):
        if arm_names is None:
            raise ValueError("arm_names are required for grouped pose datasets")
        missing = [arm for arm in arm_names if arm not in node]
        if missing:
            raise KeyError("{} is missing arms {}".format(name, missing))
        value = np.stack([node[arm][:] for arm in arm_names], axis=1)
    else:
        value = node[:]
        if value.ndim == 3:
            value = value[:, None]
    expected = (trajectory_length, len(arm_names or ("arm0",)), 4, 4)
    if value.shape != expected:
        raise ValueError(
            "{} must have shape {}, got {}".format(name, expected, value.shape)
        )
    return value


def _read_gripper_dataset(group, trajectory_length, arm_names):
    if "gripper_action" not in group:
        raise KeyError("datagen_info is missing 'gripper_action'")
    node = group["gripper_action"]
    if isinstance(node, h5py.Group):
        missing = [arm for arm in arm_names if arm not in node]
        if missing:
            raise KeyError("gripper_action is missing arms {}".format(missing))
        values = [node[arm][:] for arm in arm_names]
        if any(value.ndim != 2 for value in values):
            raise ValueError("per-arm gripper actions must have shape [T, G]")
        if len({value.shape[1] for value in values}) != 1:
            raise ValueError("all arms must have the same gripper action dimension")
        value = np.stack(values, axis=1)
    else:
        value = node[:]
        if value.ndim == 2:
            value = value[:, None]
    if value.ndim != 3 or value.shape[:2] != (
        trajectory_length,
        len(arm_names),
    ):
        raise ValueError(
            "gripper_action must have shape [T, A, G], got {}".format(value.shape)
        )
    return value


def load_target_plan_reference(dataset_path, config_path, demo_key="demo_0"):
    """Load one controller-target reference and its ordered JSON phase anchors.

    Phase durations are deliberately not loaded or inferred here. The future
    option manager will determine them online; the JSON contributes only the
    ordered phase program and object anchors.
    """
    dataset_path = _expanded_path(dataset_path)
    config_path = _expanded_path(config_path)
    demo_key = _normalize_demo_key(demo_key)
    arm_names, phases = _load_phase_specs(config_path)
    anchor_names = tuple(
        dict.fromkeys(
            phase.object_ref
            for phase in phases
            if phase.object_ref is not None
        )
    )

    with h5py.File(dataset_path, "r") as dataset:
        episode_path = "data/{}".format(demo_key)
        if episode_path not in dataset:
            available = sorted(dataset.get("data", {}).keys())
            raise KeyError(
                "{} is not present in {}; available demos: {}".format(
                    demo_key, dataset_path, available
                )
            )
        episode = dataset[episode_path]
        if "actions" not in episode:
            raise KeyError("{} is missing actions".format(episode_path))
        trajectory_length = int(episode["actions"].shape[0])
        if trajectory_length <= 0:
            raise ValueError("{} has an empty trajectory".format(episode_path))
        if "datagen_info" not in episode:
            raise KeyError("{} is missing datagen_info".format(episode_path))
        datagen_info = episode["datagen_info"]
        target_pose = _read_pose_dataset(
            datagen_info, "target_pose", trajectory_length, arm_names
        )
        eef_pose = _read_pose_dataset(
            datagen_info, "eef_pose", trajectory_length, arm_names
        )
        gripper_action = _read_gripper_dataset(
            datagen_info, trajectory_length, arm_names
        )
        if "object_poses" not in datagen_info:
            raise KeyError("datagen_info is missing 'object_poses'")
        object_pose_group = datagen_info["object_poses"]
        missing_anchors = [
            anchor for anchor in anchor_names if anchor not in object_pose_group
        ]
        if missing_anchors:
            raise KeyError(
                "{} is missing object poses for JSON anchors {}".format(
                    episode_path, missing_anchors
                )
            )
        object_poses = {
            anchor: _read_pose_dataset(
                object_pose_group, anchor, trajectory_length
            )[:, 0]
            for anchor in anchor_names
        }

    return TargetPlanReference(
        dataset_path=dataset_path,
        config_path=config_path,
        demo_key=demo_key,
        target_pose=target_pose,
        eef_pose=eef_pose,
        gripper_action=gripper_action,
        object_poses=object_poses,
        phases=phases,
        trajectory_length=trajectory_length,
        arm_names=arm_names,
    )
