"""Record option-policy rollouts in the HDF5 schema used by robomimic."""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import robosuite.utils.transform_utils as T


@dataclass
class GeneratedEpisode:
    """One successful pre-action-state trajectory."""

    actions: np.ndarray
    states: np.ndarray
    observations: dict
    model_file: str
    target_poses: np.ndarray = None
    eef_poses: np.ndarray = None
    gripper_actions: np.ndarray = None

    @property
    def num_samples(self):
        return int(self.actions.shape[0])

    def validate(self):
        if self.actions.ndim != 2 or self.num_samples <= 0:
            raise ValueError("actions must have shape [T, D] with T > 0")
        if self.states.ndim != 2 or self.states.shape[0] != self.num_samples:
            raise ValueError("states must have shape [T, S]")
        if not self.observations:
            raise ValueError("observations cannot be empty")
        for key, value in self.observations.items():
            if np.asarray(value).shape[0] != self.num_samples:
                raise ValueError(
                    "observation {!r} has {} samples, expected {}".format(
                        key, np.asarray(value).shape[0], self.num_samples
                    )
                )
        if not isinstance(self.model_file, str) or not self.model_file:
            raise ValueError("model_file must be a non-empty string")
        datagen_values = (
            self.target_poses,
            self.eef_poses,
            self.gripper_actions,
        )
        if any(value is not None for value in datagen_values):
            if not all(value is not None for value in datagen_values):
                raise ValueError(
                    "target_poses, eef_poses, and gripper_actions must be "
                    "provided together"
                )
            target_poses = np.asarray(self.target_poses)
            eef_poses = np.asarray(self.eef_poses)
            gripper_actions = np.asarray(self.gripper_actions)
            if (
                target_poses.ndim != 4
                or target_poses.shape[0] != self.num_samples
                or target_poses.shape[2:] != (4, 4)
            ):
                raise ValueError(
                    "target_poses must have shape [T, A, 4, 4]"
                )
            if eef_poses.shape != target_poses.shape:
                raise ValueError(
                    "eef_poses must have the same shape as target_poses"
                )
            if (
                gripper_actions.ndim != 3
                or gripper_actions.shape[:2] != target_poses.shape[:2]
            ):
                raise ValueError(
                    "gripper_actions must have shape [T, A, G]"
                )


class ReplayEpisodeRecorder:
    """Pair callback snapshots with the action executed on the following step.

    ``collect_option_rollout`` invokes its frame callback once after reset and
    once after every environment step. The recorder retains each current state
    and observation until the next callback supplies the action that advanced
    it, yielding robomimic's ``state_t, obs_t, action_t`` alignment.
    """

    def __init__(
        self,
        observation_keys,
        observation_defaults=None,
        record_datagen_info=False,
    ):
        self.observation_keys = tuple(observation_keys)
        if not self.observation_keys:
            raise ValueError("observation_keys cannot be empty")
        self.observation_defaults = {
            key: np.asarray(value).copy()
            for key, value in (observation_defaults or {}).items()
        }
        unknown_defaults = sorted(
            set(self.observation_defaults) - set(self.observation_keys)
        )
        if unknown_defaults:
            raise ValueError(
                "observation defaults contain unknown keys {}".format(
                    unknown_defaults
                )
            )
        self._actions = []
        self._states = []
        self._observations = {key: [] for key in self.observation_keys}
        self._pending_state = None
        self._pending_observation = None
        self.record_datagen_info = bool(record_datagen_info)
        self._target_poses = []
        self._recorded_eef_poses = []
        self._gripper_actions = []
        self._pending_eef_pose = None
        self._model_file = None

    @staticmethod
    def _current_eef_poses(replay):
        getter = getattr(replay, "_robot_eef_poses", None)
        if getter is None:
            interface = getattr(replay, "env_interface", None)
            getter = getattr(interface, "get_robot_eef_poses", None)
        if getter is None:
            raise RuntimeError(
                "datagen recording requires a multi-arm EEF pose getter"
            )
        poses = np.asarray(getter(), dtype=np.float64)
        if poses.ndim == 2:
            poses = poses[None]
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError(
                "EEF poses must have shape [A, 4, 4], got {}".format(
                    poses.shape
                )
            )
        return poses.copy()

    @staticmethod
    def _executed_target_poses(replay):
        poses = getattr(replay, "last_planned_target_pose", None)
        if poses is None:
            raise RuntimeError(
                "datagen recording received an action without a planned target pose"
            )
        poses = np.asarray(poses, dtype=np.float64)
        if poses.ndim == 2:
            poses = poses[None]
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError(
                "planned target poses must have shape [A, 4, 4], got {}".format(
                    poses.shape
                )
            )
        return poses.copy()

    @staticmethod
    def _executed_gripper_actions(replay):
        interface = getattr(replay, "env_interface", None)
        extract = getattr(interface, "action_to_gripper_actions", None)
        if extract is None:
            raise RuntimeError(
                "datagen recording requires action_to_gripper_actions"
            )
        actions = np.asarray(extract(replay.last_action), dtype=np.float64)
        if actions.ndim == 1:
            actions = actions[None]
        if actions.ndim != 2:
            raise ValueError(
                "gripper actions must have shape [A, G], got {}".format(
                    actions.shape
                )
            )
        return actions.copy()

    @staticmethod
    def _simulator_state(replay):
        return np.asarray(
            replay.env.base_env.sim.get_state().flatten(), dtype=np.float64
        ).copy()

    def __call__(self, replay):
        current_observation = replay.last_env_observation
        if current_observation is None:
            raise RuntimeError("replay callback received no environment observation")
        missing = [
            key
            for key in self.observation_keys
            if key not in current_observation and key not in self.observation_defaults
        ]
        if missing:
            raise KeyError("environment observation is missing keys {}".format(missing))

        if self._model_file is None:
            self._model_file = str(replay.env.get_state()["model"])

        if replay.last_action is not None:
            if self._pending_state is None or self._pending_observation is None:
                raise RuntimeError("received an action before the initial snapshot")
            self._actions.append(np.asarray(replay.last_action).copy())
            self._states.append(self._pending_state)
            for key in self.observation_keys:
                self._observations[key].append(self._pending_observation[key])
            if self.record_datagen_info:
                if self._pending_eef_pose is None:
                    raise RuntimeError("received an action before the initial EEF pose")
                target_poses = self._executed_target_poses(replay)
                gripper_actions = self._executed_gripper_actions(replay)
                if (
                    target_poses.shape[0] != self._pending_eef_pose.shape[0]
                    or gripper_actions.shape[0] != target_poses.shape[0]
                ):
                    raise ValueError(
                        "target, EEF, and gripper arm counts do not match"
                    )
                self._target_poses.append(target_poses)
                self._recorded_eef_poses.append(self._pending_eef_pose)
                self._gripper_actions.append(gripper_actions)

        self._pending_state = self._simulator_state(replay)
        self._pending_observation = {
            key: np.atleast_1d(
                np.asarray(
                    current_observation.get(key, self.observation_defaults.get(key))
                )
            ).copy()
            for key in self.observation_keys
        }
        if self.record_datagen_info:
            self._pending_eef_pose = self._current_eef_poses(replay)

    def episode(self):
        episode = GeneratedEpisode(
            actions=np.asarray(self._actions),
            states=np.asarray(self._states),
            observations={
                key: np.asarray(values) for key, values in self._observations.items()
            },
            model_file=self._model_file,
            target_poses=(
                np.asarray(self._target_poses)
                if self.record_datagen_info
                else None
            ),
            eef_poses=(
                np.asarray(self._recorded_eef_poses)
                if self.record_datagen_info
                else None
            ),
            gripper_actions=(
                np.asarray(self._gripper_actions)
                if self.record_datagen_info
                else None
            ),
        )
        episode.validate()
        return episode


def _axis_angle_to_rotation_6d(axis_angles):
    axis_angles = np.asarray(axis_angles)
    matrices = np.stack(
        [T.quat2mat(T.axisangle2quat(value)) for value in axis_angles], axis=0
    )
    return matrices[:, :2, :].reshape(axis_angles.shape[0], 6).astype(np.float32)


def target_dict_from_poses(target_poses, gripper_actions):
    """Build BC-ready absolute target fields for two synchronized arms."""
    target_poses = np.asarray(target_poses)
    gripper_actions = np.asarray(gripper_actions)
    if target_poses.ndim != 4 or target_poses.shape[1:] != (2, 4, 4):
        raise ValueError(
            "target_poses must have shape [T, 2, 4, 4], got {}".format(
                target_poses.shape
            )
        )
    if (
        gripper_actions.ndim != 3
        or gripper_actions.shape[:2] != target_poses.shape[:2]
    ):
        raise ValueError(
            "gripper_actions must have shape [T, 2, G], got {}".format(
                gripper_actions.shape
            )
        )

    positions = target_poses[:, :, :3, 3].astype(np.float32)
    rotations_6d = target_poses[:, :, :2, :3].reshape(
        target_poses.shape[0], 2, 6
    ).astype(np.float32)
    grippers = gripper_actions.astype(np.float32)
    return {
        "right_abs_pos": positions[:, 0],
        "right_abs_rot_6d": rotations_6d[:, 0],
        "right_gripper": grippers[:, 0],
        "left_abs_pos": positions[:, 1],
        "left_abs_rot_6d": rotations_6d[:, 1],
        "left_gripper": grippers[:, 1],
    }


def action_dict_from_actions(
    actions, layout="interleaved", representation="relative"
):
    """Build named fields from a bimanual Cartesian action vector."""
    actions = np.asarray(actions)
    if actions.ndim != 2 or actions.shape[1] < 14 or actions.shape[1] % 2:
        raise ValueError(
            "expected actions with shape [T, 2 * (6 + G)], got {}".format(
                actions.shape
            )
        )
    if layout not in ("interleaved", "whole_body"):
        raise ValueError("unknown bimanual action layout {!r}".format(layout))
    if representation not in ("relative", "absolute"):
        raise ValueError("unknown action representation {!r}".format(representation))

    if layout == "interleaved":
        arm_dim = actions.shape[1] // 2
        right_pose = actions[:, :6]
        right_gripper = actions[:, 6:arm_dim]
        left_pose = actions[:, arm_dim:arm_dim + 6]
        left_gripper = actions[:, arm_dim + 6:]
    else:
        gripper_dim = (actions.shape[1] - 12) // 2
        if gripper_dim <= 0 or 12 + 2 * gripper_dim != actions.shape[1]:
            raise ValueError(
                "whole_body layout requires shape [T, 12 + 2 * G], got {}".format(
                    actions.shape
                )
            )
        right_pose = actions[:, :6]
        left_pose = actions[:, 6:12]
        right_gripper = actions[:, 12:12 + gripper_dim]
        left_gripper = actions[:, 12 + gripper_dim:]

    prefix = "rel" if representation == "relative" else "abs"
    right_rot = right_pose[:, 3:6]
    left_rot = left_pose[:, 3:6]
    return {
        "right_{}_pos".format(prefix): right_pose[:, 0:3].astype(np.float32),
        "right_{}_rot_axis_angle".format(prefix): right_rot.astype(np.float32),
        "right_{}_rot_6d".format(prefix): _axis_angle_to_rotation_6d(right_rot),
        "right_gripper": right_gripper.astype(np.float32),
        "left_{}_pos".format(prefix): left_pose[:, 0:3].astype(np.float32),
        "left_{}_rot_axis_angle".format(prefix): left_rot.astype(np.float32),
        "left_{}_rot_6d".format(prefix): _axis_angle_to_rotation_6d(left_rot),
        "left_gripper": left_gripper.astype(np.float32),
    }


class RobomimicDatasetWriter:
    """Incrementally write successful episodes without retaining the dataset."""

    def __init__(
        self,
        path,
        env_args,
        metadata=None,
        action_layout="interleaved",
        action_representation="relative",
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raise FileExistsError("output already exists: {}".format(self.path))
        self._file = h5py.File(str(self.path), "w")
        self._data = self._file.create_group("data")
        self._data.attrs["env_args"] = str(env_args)
        for key, value in (metadata or {}).items():
            self._data.attrs[str(key)] = value
        self._episode_count = 0
        self._total = 0
        self.action_layout = action_layout
        self.action_representation = action_representation

    @property
    def episode_count(self):
        return self._episode_count

    def add_episode(self, episode):
        episode.validate()
        group = self._data.create_group("demo_{}".format(self._episode_count))
        group.create_dataset("actions", data=episode.actions)
        group.create_dataset("states", data=episode.states)
        obs_group = group.create_group("obs")
        for key, value in episode.observations.items():
            obs_group.create_dataset(key, data=value, compression="gzip")
        action_group = group.create_group("action_dict")
        for key, value in action_dict_from_actions(
            episode.actions,
            layout=self.action_layout,
            representation=self.action_representation,
        ).items():
            action_group.create_dataset(key, data=value)
        if episode.target_poses is not None:
            datagen_group = group.create_group("datagen_info")
            datagen_group.create_dataset("target_pose", data=episode.target_poses)
            datagen_group.create_dataset("eef_pose", data=episode.eef_poses)
            datagen_group.create_dataset(
                "gripper_action", data=episode.gripper_actions
            )
            target_group = group.create_group("target_dict")
            target_group.attrs["representation"] = "absolute"
            target_group.attrs["rotation_format"] = "rotation_6d"
            target_group.attrs["layout"] = "right_then_left"
            for key, value in target_dict_from_poses(
                episode.target_poses, episode.gripper_actions
            ).items():
                target_group.create_dataset(key, data=value)
        group.attrs["model_file"] = episode.model_file
        group.attrs["num_samples"] = episode.num_samples
        self._episode_count += 1
        self._total += episode.num_samples
        self._data.attrs["total"] = self._total
        self._file.flush()

    def close(self):
        if self._file is not None:
            self._data.attrs["total"] = self._total
            self._file.close()
            self._file = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def merge_dataset_shards(shard_paths, output_path, metadata=None):
    """Merge worker shards into one consecutively numbered HDF5 dataset."""
    shard_paths = [Path(path) for path in shard_paths]
    if not shard_paths:
        raise ValueError("at least one shard is required")
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError("output already exists: {}".format(output_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    episode_count = 0
    total = 0
    with h5py.File(str(output_path), "w") as output:
        output_data = output.create_group("data")
        for shard_index, shard_path in enumerate(shard_paths):
            with h5py.File(str(shard_path), "r") as shard:
                shard_data = shard["data"]
                if shard_index == 0:
                    output_data.attrs["env_args"] = shard_data.attrs["env_args"]
                elif shard_data.attrs["env_args"] != output_data.attrs["env_args"]:
                    raise ValueError("worker shards have different env_args")
                names = sorted(
                    shard_data.keys(), key=lambda name: int(name.rsplit("_", 1)[1])
                )
                for name in names:
                    destination = "demo_{}".format(episode_count)
                    shard.copy(shard_data[name], output_data, name=destination)
                    total += int(shard_data[name].attrs["num_samples"])
                    episode_count += 1
        output_data.attrs["total"] = total
        for key, value in (metadata or {}).items():
            output_data.attrs[str(key)] = value
    return episode_count, total
