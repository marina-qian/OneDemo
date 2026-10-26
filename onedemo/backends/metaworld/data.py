"""Task-agnostic Meta-World trajectory recording and declarative semantics."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping, Tuple

import numpy as np


def _names(model, kind, count):
    accessor = getattr(model, kind)
    return tuple(str(accessor(index).name) for index in range(int(count)))


def _site_quaternions(model, data):
    import mujoco

    result = np.empty((int(model.nsite), 4), dtype=np.float64)
    for index in range(int(model.nsite)):
        mujoco.mju_mat2Quat(result[index], data.site(index).xmat.reshape(-1))
    return result


def _snapshot(env):
    model, data = env.model, env.data
    contacts = []
    if int(data.ncon):
        import mujoco

        for index in range(int(data.ncon)):
            contact = data.contact[index]
            force = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(model, data, index, force)
            contacts.append(
                (
                    int(contact.geom1),
                    int(contact.geom2),
                    float(contact.dist),
                    force,
                )
            )
    left_pad = np.asarray(env.get_body_com("leftpad"), dtype=np.float64)
    right_pad = np.asarray(env.get_body_com("rightpad"), dtype=np.float64)
    return {
        "body_positions": np.asarray(data.xpos, dtype=np.float64).copy(),
        "body_quaternions": np.asarray(data.xquat, dtype=np.float64).copy(),
        "site_positions": np.asarray(data.site_xpos, dtype=np.float64).copy(),
        "site_quaternions": _site_quaternions(model, data),
        # Meta-World policies define their hand command against get_endeff_pos;
        # tcp_center is a separate reward/contact point offset between pads.
        "eef_position": np.asarray(env.get_endeff_pos(), dtype=np.float64).copy(),
        "eef_quaternion": np.asarray(data.body("hand").xquat, dtype=np.float64).copy(),
        "gripper_opening": float(np.linalg.norm(left_pad - right_pad)),
        "contacts": contacts,
    }


@dataclass(frozen=True)
class MetaWorldTrajectory:
    """A portable simulator trace with no task-specific phase assumptions."""

    env_name: str
    benchmark_seed: int
    task_index: int
    reset_seed: int
    task_data: np.ndarray
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    info_keys: Tuple[str, ...]
    info_values: np.ndarray
    body_names: Tuple[str, ...]
    body_positions: np.ndarray
    body_quaternions: np.ndarray
    site_names: Tuple[str, ...]
    site_positions: np.ndarray
    site_quaternions: np.ndarray
    geom_names: Tuple[str, ...]
    eef_positions: np.ndarray
    eef_quaternions: np.ndarray
    gripper_opening: np.ndarray
    contact_offsets: np.ndarray
    contact_geom1: np.ndarray
    contact_geom2: np.ndarray
    contact_distances: np.ndarray
    contact_forces: np.ndarray
    initial_qpos: np.ndarray
    initial_qvel: np.ndarray
    initial_mocap_pos: np.ndarray
    initial_mocap_quat: np.ndarray
    initial_model_body_pos: np.ndarray
    initial_model_site_pos: np.ndarray

    def __post_init__(self):
        observations = np.asarray(self.observations, dtype=np.float64)
        actions = np.asarray(self.actions, dtype=np.float64)
        length = len(actions)
        if observations.ndim != 2 or len(observations) != length + 1:
            raise ValueError("observations must have shape [T+1,D]")
        if actions.ndim != 2 or length <= 0:
            raise ValueError("actions must be a nonempty matrix")
        for name in (
            "body_positions",
            "body_quaternions",
            "site_positions",
            "site_quaternions",
            "eef_positions",
            "eef_quaternions",
            "gripper_opening",
        ):
            if len(np.asarray(getattr(self, name))) != length + 1:
                raise ValueError("{} must have T+1 snapshots".format(name))
        if np.asarray(self.info_values).shape != (length, len(self.info_keys)):
            raise ValueError("info_values shape disagrees with info_keys")
        offsets = np.asarray(self.contact_offsets, dtype=np.int64)
        if offsets.shape != (length + 2,) or offsets[0] != 0:
            raise ValueError("contact_offsets must delimit T+1 snapshots")
        if offsets[-1] != len(self.contact_geom1):
            raise ValueError("contact offsets disagree with contact arrays")

    @property
    def trajectory_length(self):
        return len(self.actions)

    def info(self, key):
        return self.info_values[:, self.info_keys.index(str(key))]

    def entity_positions(self, kind, name):
        if kind == "body":
            return self.body_positions[:, self.body_names.index(str(name))]
        if kind == "site":
            return self.site_positions[:, self.site_names.index(str(name))]
        if kind == "observation":
            slices = {
                "object": slice(4, 7),
                "object2": slice(11, 14),
                "goal": slice(-3, None),
            }
            if str(name) not in slices:
                raise ValueError("unknown observation anchor {!r}".format(name))
            return self.observations[:, slices[str(name)]]
        raise ValueError("entity kind must be body, site, or observation")

    def contacts_at(self, snapshot_index):
        start = int(self.contact_offsets[int(snapshot_index)])
        end = int(self.contact_offsets[int(snapshot_index) + 1])
        return {
            "geom1": self.contact_geom1[start:end],
            "geom2": self.contact_geom2[start:end],
            "distance": self.contact_distances[start:end],
            "force": self.contact_forces[start:end],
        }


def collect_metaworld_trajectory(
    env_name,
    benchmark_seed=0,
    task_index=0,
    reset_seed=None,
    max_steps=500,
    post_success_steps=19,
):
    """Record an official scripted-policy rollout for any supported V3 task."""
    from metaworld import MT1
    from metaworld.policies import ENV_POLICY_MAP

    env_name = str(env_name)
    benchmark = MT1(env_name, seed=int(benchmark_seed))
    task_index = int(task_index)
    if not 0 <= task_index < len(benchmark.train_tasks):
        raise IndexError("task_index outside the MT1 task set")
    reset_seed = int(benchmark_seed) + task_index if reset_seed is None else int(reset_seed)
    task = benchmark.train_tasks[task_index]
    env = benchmark.train_classes[env_name]()
    env.seed(reset_seed)
    env.set_task(task)
    observation, _ = env.reset(seed=reset_seed)
    policy = ENV_POLICY_MAP[env_name]()
    body_names = _names(env.model, "body", env.model.nbody)
    site_names = _names(env.model, "site", env.model.nsite)
    geom_names = _names(env.model, "geom", env.model.ngeom)
    initial = {
        "qpos": np.asarray(env.data.qpos).copy(),
        "qvel": np.asarray(env.data.qvel).copy(),
        "mocap_pos": np.asarray(env.data.mocap_pos).copy(),
        "mocap_quat": np.asarray(env.data.mocap_quat).copy(),
        "model_body_pos": np.asarray(env.model.body_pos).copy(),
        "model_site_pos": np.asarray(env.model.site_pos).copy(),
    }
    observations = [np.asarray(observation).copy()]
    actions, rewards, terminated_values, truncated_values, infos = [], [], [], [], []
    snapshots = [_snapshot(env)]
    first_success = None
    for step in range(int(max_steps)):
        action = policy.get_action(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        actions.append(np.asarray(action).copy())
        rewards.append(float(reward))
        terminated_values.append(bool(terminated))
        truncated_values.append(bool(truncated))
        infos.append(dict(info))
        observations.append(np.asarray(observation).copy())
        snapshots.append(_snapshot(env))
        if bool(info.get("success", False)) and first_success is None:
            first_success = step
        if terminated or truncated or (
            first_success is not None and step >= first_success + int(post_success_steps)
        ):
            break
    env.close()
    if first_success is None:
        raise RuntimeError("scripted policy did not solve {} task {}".format(env_name, task_index))
    info_keys = tuple(
        sorted(
            {
            key
            for info in infos
            for key, value in info.items()
            if np.asarray(value).ndim == 0
            }
        )
    )
    info_values = np.full((len(infos), len(info_keys)), np.nan, dtype=np.float64)
    for row, info in enumerate(infos):
        for column, key in enumerate(info_keys):
            if key in info and np.asarray(info[key]).ndim == 0:
                info_values[row, column] = float(info[key])
    contact_offsets = [0]
    contact_geom1, contact_geom2, contact_distances, contact_forces = [], [], [], []
    for snapshot in snapshots:
        for geom1, geom2, distance, force in snapshot["contacts"]:
            contact_geom1.append(geom1)
            contact_geom2.append(geom2)
            contact_distances.append(distance)
            contact_forces.append(force)
        contact_offsets.append(len(contact_geom1))
    return MetaWorldTrajectory(
        env_name=env_name,
        benchmark_seed=int(benchmark_seed),
        task_index=task_index,
        reset_seed=reset_seed,
        task_data=np.frombuffer(task.data, dtype=np.uint8).copy(),
        observations=np.asarray(observations),
        actions=np.asarray(actions),
        rewards=np.asarray(rewards),
        terminated=np.asarray(terminated_values),
        truncated=np.asarray(truncated_values),
        info_keys=info_keys,
        info_values=info_values,
        body_names=body_names,
        body_positions=np.asarray([value["body_positions"] for value in snapshots]),
        body_quaternions=np.asarray([value["body_quaternions"] for value in snapshots]),
        site_names=site_names,
        site_positions=np.asarray([value["site_positions"] for value in snapshots]),
        site_quaternions=np.asarray([value["site_quaternions"] for value in snapshots]),
        geom_names=geom_names,
        eef_positions=np.asarray([value["eef_position"] for value in snapshots]),
        eef_quaternions=np.asarray([value["eef_quaternion"] for value in snapshots]),
        gripper_opening=np.asarray([value["gripper_opening"] for value in snapshots]),
        contact_offsets=np.asarray(contact_offsets),
        contact_geom1=np.asarray(contact_geom1, dtype=np.int64),
        contact_geom2=np.asarray(contact_geom2, dtype=np.int64),
        contact_distances=np.asarray(contact_distances, dtype=np.float64),
        contact_forces=np.asarray(contact_forces, dtype=np.float64).reshape(-1, 6),
        initial_qpos=initial["qpos"],
        initial_qvel=initial["qvel"],
        initial_mocap_pos=initial["mocap_pos"],
        initial_mocap_quat=initial["mocap_quat"],
        initial_model_body_pos=initial["model_body_pos"],
        initial_model_site_pos=initial["model_site_pos"],
    )


_ARRAY_FIELDS = (
    "task_data", "observations", "actions", "rewards", "terminated", "truncated",
    "info_values", "body_positions", "body_quaternions", "site_positions",
    "site_quaternions", "eef_positions", "eef_quaternions", "gripper_opening",
    "contact_offsets", "contact_geom1", "contact_geom2", "contact_distances",
    "contact_forces", "initial_qpos", "initial_qvel", "initial_mocap_pos",
    "initial_mocap_quat", "initial_model_body_pos", "initial_model_site_pos",
)


def save_metaworld_trajectory(trajectory, path):
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {name: getattr(trajectory, name) for name in _ARRAY_FIELDS}
    payload.update(
        env_name=np.asarray(trajectory.env_name),
        benchmark_seed=np.asarray(trajectory.benchmark_seed),
        task_index=np.asarray(trajectory.task_index),
        reset_seed=np.asarray(trajectory.reset_seed),
        info_keys=np.asarray(trajectory.info_keys),
        body_names=np.asarray(trajectory.body_names),
        site_names=np.asarray(trajectory.site_names),
        geom_names=np.asarray(trajectory.geom_names),
    )
    np.savez_compressed(path, **payload)
    return path


def load_metaworld_trajectory(path):
    with np.load(Path(path).expanduser().resolve(), allow_pickle=False) as data:
        kwargs = {name: data[name] for name in _ARRAY_FIELDS}
        return MetaWorldTrajectory(
            env_name=str(data["env_name"].item()),
            benchmark_seed=int(data["benchmark_seed"].item()),
            task_index=int(data["task_index"].item()),
            reset_seed=int(data["reset_seed"].item()),
            info_keys=tuple(data["info_keys"].tolist()),
            body_names=tuple(data["body_names"].tolist()),
            site_names=tuple(data["site_names"].tolist()),
            geom_names=tuple(data["geom_names"].tolist()),
            **kwargs,
        )


def resolve_reference_path(manifest_path, reference=None):
    """Resolve a CLI override, or a reference path relative to the manifest."""
    if reference is not None:
        return Path(reference).expanduser().resolve()
    manifest = load_task_manifest(manifest_path)
    if manifest.get("reference"):
        path = Path(manifest["reference"]).expanduser()
        if not path.is_absolute():
            path = Path(manifest_path).expanduser().resolve().parent / path
        return path.resolve()
    return (Path("data") / "metaworld" / manifest["env_name"] / "reference.npz").resolve()


def load_task_manifest(path):
    manifest = json.loads(Path(path).expanduser().resolve().read_text())
    if int(manifest.get("schema_version", 0)) != 1:
        raise ValueError("unsupported Meta-World task manifest schema")
    if not manifest.get("env_name") or not manifest.get("phases"):
        raise ValueError("manifest requires env_name and phases")
    return manifest


def _compare(values, operator, threshold):
    operations = {
        ">": np.greater,
        ">=": np.greater_equal,
        "<": np.less,
        "<=": np.less_equal,
    }
    if operator not in operations:
        raise ValueError("unsupported comparison operator {}".format(operator))
    return operations[operator](values, float(threshold))


def _detector_values(trajectory, detector):
    signal = str(detector["signal"])
    if signal.startswith("action:"):
        return trajectory.actions[:, int(signal.split(":", 1)[1])]
    if signal.startswith("info:"):
        return trajectory.info(signal.split(":", 1)[1])
    if signal == "gripper_opening":
        return trajectory.gripper_opening[:-1]
    parts = signal.split(":")
    if len(parts) == 4 and parts[0] in {"body", "site"} and parts[2] == "position":
        return trajectory.entity_positions(parts[0], parts[1])[:-1, int(parts[3])]
    if len(parts) == 2 and parts[0] == "eef_position":
        return trajectory.eef_positions[:-1, int(parts[1])]
    raise ValueError("unsupported detector signal {}".format(signal))


def infer_manifest_phase_starts(trajectory, manifest):
    if trajectory.env_name != manifest["env_name"]:
        raise ValueError("trajectory and manifest environment names disagree")
    starts = []
    for phase in manifest["phases"]:
        detector = phase["start"]
        if detector["type"] == "index":
            index = int(detector["value"])
        elif detector["type"] == "threshold":
            values = np.asarray(_detector_values(trajectory, detector), dtype=np.float64)
            threshold = float(detector["value"])
            if detector.get("relative_to_initial", False):
                threshold += float(values[0])
            candidates = np.flatnonzero(
                _compare(values, str(detector.get("operator", ">=")), threshold)
            )
            minimum = 0 if not starts else starts[-1] + 1
            candidates = candidates[candidates >= minimum]
            if not len(candidates):
                raise ValueError("phase {} detector never fired".format(phase["name"]))
            index = int(candidates[0])
        else:
            raise ValueError("unsupported phase detector type")
        if starts and index <= starts[-1]:
            raise ValueError("phase starts must be strictly increasing")
        starts.append(index)
    return tuple(starts)
