"""Manifest-bound Meta-World reference programs and XYZ-warp replay."""

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class MetaWorldReferenceProgram:
    env_name: str
    benchmark_seed: int
    task_index: int
    observations: np.ndarray
    actions: np.ndarray
    next_observations: np.ndarray
    rewards: np.ndarray
    successes: np.ndarray
    phase_names: Tuple[str, ...]
    phase_start_indices: Tuple[int, ...]
    phase_object_refs: Tuple[str, ...]
    source_anchor_positions: Mapping[str, np.ndarray]
    phase_warps: Tuple[Mapping[str, object], ...] = ()
    anchor_specs: Mapping[str, Mapping[str, str]] = None
    agent_positions: Optional[np.ndarray] = None
    source_anchor_trajectories: Optional[Mapping[str, np.ndarray]] = None
    initial_mocap_position: Optional[np.ndarray] = None

    def __post_init__(self):
        observations = np.asarray(self.observations, dtype=np.float64)
        actions = np.asarray(self.actions, dtype=np.float64)
        next_observations = np.asarray(self.next_observations, dtype=np.float64)
        rewards = np.asarray(self.rewards, dtype=np.float64).reshape(-1)
        successes = np.asarray(self.successes, dtype=bool).reshape(-1)
        if observations.ndim != 2 or next_observations.shape != observations.shape:
            raise ValueError("observations and next_observations must agree")
        if actions.ndim != 2 or actions.shape[1] != 4:
            raise ValueError("Meta-World actions must have shape [T,4]")
        length = len(actions)
        if length <= 0 or any(
            len(values) != length
            for values in (observations, next_observations, rewards, successes)
        ):
            raise ValueError("reference arrays must have one common nonzero length")
        names = tuple(str(value) for value in self.phase_names)
        starts = tuple(int(value) for value in self.phase_start_indices)
        refs = tuple(str(value) for value in self.phase_object_refs)
        if len(names) != len(starts) or len(names) != len(refs):
            raise ValueError("phase metadata lengths disagree")
        if not starts or starts[0] != 0 or starts[-1] >= length:
            raise ValueError("phase starts must begin at zero and lie in the reference")
        if any(right <= left for left, right in zip(starts, starts[1:])):
            raise ValueError("phase starts must be strictly increasing")
        anchors = {
            str(name): np.asarray(position, dtype=np.float64).reshape(3)
            for name, position in self.source_anchor_positions.items()
        }
        missing = sorted(set(refs) - set(anchors))
        if missing:
            raise ValueError("missing source anchors {}".format(missing))
        object.__setattr__(self, "observations", observations)
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "next_observations", next_observations)
        object.__setattr__(self, "rewards", rewards)
        object.__setattr__(self, "successes", successes)
        object.__setattr__(self, "phase_names", names)
        object.__setattr__(self, "phase_start_indices", starts)
        object.__setattr__(self, "phase_object_refs", refs)
        object.__setattr__(self, "source_anchor_positions", anchors)
        warps = tuple(dict(value) for value in self.phase_warps)
        if warps and len(warps) != len(names):
            raise ValueError("phase_warps must match phase_names")
        if not warps:
            warps = tuple({"type": "anchor", "anchor": ref} for ref in refs)
        object.__setattr__(self, "phase_warps", warps)
        anchor_specs = {} if self.anchor_specs is None else {
            str(name): dict(spec) for name, spec in self.anchor_specs.items()
        }
        object.__setattr__(self, "anchor_specs", anchor_specs)
        anchor_trajectories = (
            {
                name: np.repeat(position[None], length + 1, axis=0)
                for name, position in anchors.items()
            }
            if self.source_anchor_trajectories is None
            else {
                str(name): np.asarray(positions, dtype=np.float64)
                for name, positions in self.source_anchor_trajectories.items()
            }
        )
        missing_trajectories = sorted(set(anchors) - set(anchor_trajectories))
        if missing_trajectories:
            raise ValueError(
                "missing source anchor trajectories {}".format(
                    missing_trajectories
                )
            )
        for name, positions in anchor_trajectories.items():
            if positions.shape != (length + 1, 3):
                raise ValueError(
                    "source anchor trajectory {!r} must have shape [T+1,3]".format(
                        name
                    )
                )
            if name in anchors and not np.allclose(
                positions[0], anchors[name], rtol=0.0, atol=1e-9
            ):
                raise ValueError(
                    "source anchor trajectory {!r} does not begin at its "
                    "source anchor position".format(name)
                )
        object.__setattr__(self, "source_anchor_trajectories", anchor_trajectories)
        agent_positions = (
            np.vstack([observations[:, :3], next_observations[-1:, :3]])
            if self.agent_positions is None
            else np.asarray(self.agent_positions, dtype=np.float64)
        )
        if agent_positions.shape != (length + 1, 3):
            raise ValueError("agent_positions must have shape [T+1,3]")
        object.__setattr__(self, "agent_positions", agent_positions)
        initial_mocap_position = (
            agent_positions[0]
            if self.initial_mocap_position is None
            else np.asarray(self.initial_mocap_position, dtype=np.float64).reshape(3)
        )
        object.__setattr__(
            self, "initial_mocap_position", initial_mocap_position
        )

    @property
    def phase_sequence(self):
        return tuple(range(len(self.phase_names)))

    @property
    def phase_sequences(self):
        return (self.phase_sequence,)

    @property
    def trajectory_length(self):
        return len(self.actions)

    @property
    def observation_dimension(self):
        return self.observations.shape[1]

    def semantic_phase_index(self, reference_index):
        return int(np.searchsorted(self.phase_start_indices, reference_index, side="right") - 1)


def reference_from_trajectory(trajectory, manifest):
    """Bind generic simulator data to task semantics from a separate manifest."""
    from onedemo.backends.metaworld.data import infer_manifest_phase_starts

    if manifest.get("agent", {}).get("signal") != "end_effector":
        raise ValueError("manifest agent signal must be end_effector")
    starts = infer_manifest_phase_starts(trajectory, manifest)
    names = tuple(str(phase["name"]) for phase in manifest["phases"])
    warps = tuple(dict(phase["warp"]) for phase in manifest["phases"])
    anchor_specs = {str(name): dict(spec) for name, spec in manifest["anchors"].items()}
    for warp in warps:
        referenced = (
            (str(warp["anchor"]),)
            if warp.get("type") == "anchor"
            else (str(warp["from"]), str(warp["to"]))
            if warp.get("type") == "blend"
            else ()
        )
        if not referenced:
            raise ValueError("phase warp must be anchor or blend")
        missing = sorted(set(referenced) - set(anchor_specs))
        if missing:
            raise ValueError("phase warp references missing anchors {}".format(missing))
    source_anchors = {}
    source_anchor_trajectories = {}
    for name, spec in anchor_specs.items():
        sample = str(spec.get("sample", "phase_entry"))
        if sample not in {"initial", "phase_entry"}:
            raise ValueError("anchor sample must be 'initial' or 'phase_entry'")
        positions = trajectory.entity_positions(
            str(spec["kind"]), str(spec["name"])
        )
        source_anchor_trajectories[name] = positions
        source_anchors[name] = positions[0]
    phase_refs = tuple(
        str(warp.get("anchor", warp.get("to"))) for warp in warps
    )
    successes = (
        trajectory.info("success") >= 0.5
        if "success" in trajectory.info_keys
        else np.zeros(trajectory.trajectory_length, dtype=bool)
    )
    return MetaWorldReferenceProgram(
        env_name=trajectory.env_name,
        benchmark_seed=trajectory.benchmark_seed,
        task_index=trajectory.task_index,
        observations=trajectory.observations[:-1],
        actions=trajectory.actions,
        next_observations=trajectory.observations[1:],
        rewards=trajectory.rewards,
        successes=successes,
        phase_names=names,
        phase_start_indices=starts,
        phase_object_refs=phase_refs,
        source_anchor_positions=source_anchors,
        phase_warps=warps,
        anchor_specs=anchor_specs,
        agent_positions=trajectory.eef_positions,
        source_anchor_trajectories=source_anchor_trajectories,
        initial_mocap_position=trajectory.initial_mocap_pos[0],
    )


def load_metaworld_program(trajectory_path, manifest_path):
    from onedemo.backends.metaworld.data import (
        load_metaworld_trajectory,
        load_task_manifest,
    )

    return reference_from_trajectory(
        load_metaworld_trajectory(trajectory_path), load_task_manifest(manifest_path)
    )


class MetaWorldReplay:
    """Track a manifest-anchored reference using XYZ-only Meta-World actions."""

    def __init__(
        self,
        reference,
        default_seed=0,
        residual_pos_scale=0.03,
        tracking_gain=1.0,
        tracking_correction_alpha=1.0,
        action_smoothing_alpha=0.0,
        control_mode="hybrid",
        render_mode=None,
        camera_name=None,
        width=480,
        height=480,
        task_set_seed=None,
        fresh_initializations=True,
        interpolate_phase_transitions=True,
        transition_pos_step_size=0.01,
    ):
        from metaworld import MT1

        self.reference = reference
        self.default_seed = int(default_seed)
        self.residual_pos_scale = float(residual_pos_scale)
        self.tracking_gain = float(tracking_gain)
        self.tracking_correction_alpha = float(tracking_correction_alpha)
        if not 0.0 <= self.tracking_correction_alpha <= 1.0:
            raise ValueError("tracking_correction_alpha must be in [0, 1]")
        self.action_smoothing_alpha = float(action_smoothing_alpha)
        if not 0.0 <= self.action_smoothing_alpha <= 1.0:
            raise ValueError("action_smoothing_alpha must be in [0, 1]")
        self.control_mode = str(control_mode)
        if self.control_mode not in {"hybrid", "target_only", "mocap_target"}:
            raise ValueError(
                "control_mode must be 'hybrid', 'target_only', or 'mocap_target'"
            )
        self.interpolate_phase_transitions = bool(interpolate_phase_transitions)
        self.transition_pos_step_size = float(transition_pos_step_size)
        if self.transition_pos_step_size <= 0.0:
            raise ValueError("transition_pos_step_size must be positive")
        self.task_set_seed = (
            int(reference.benchmark_seed)
            if task_set_seed is None
            else int(task_set_seed)
        )
        self.fresh_initializations = bool(fresh_initializations)
        self.benchmark = MT1(reference.env_name, seed=self.task_set_seed)
        self.env = self.benchmark.train_classes[reference.env_name](
            render_mode=render_mode,
            camera_name=camera_name,
            width=int(width),
            height=int(height),
        )
        self.source_mocap_positions = self._reconstruct_source_mocap_positions()
        self.reference_cursor = 0
        self.current_phase_index = -1
        self.current_reference_end = 0
        self.held_plan_action = np.zeros(3, dtype=np.float64)
        self.last_env_observation = reference.observations[0].copy()
        self.last_info = {}
        self.control_steps = 0
        self.goal_achieved_steps = 0
        self.ever_succeeded = False
        self.selected_demo_index = 0
        self.live_anchor_positions = {}
        self.initial_live_anchor_positions = {}
        self.phase_anchor_displacements = [
            {} for _ in self.reference.phase_names
        ]
        self.phase_reference_start_indices = np.zeros(
            len(self.reference.phase_names), dtype=np.int64
        )
        self._tracking_errors = []
        self._smoothed_tracking_action = np.zeros(3, dtype=np.float64)
        self._previous_arm_action = None
        self._previous_gripper_action = None
        # MT1 materializes a bank of 50 tasks whose rand_vec values are frozen
        # by set_task().  Replay rollouts instead use the reference task as a
        # task-type template and sample a deterministic fresh rand_vec from
        # every (task_set_seed, episode_seed) pair.
        self._task_index = int(reference.task_index)
        if not 0 <= self._task_index < len(self.benchmark.train_tasks):
            raise IndexError("reference task_index outside the MT1 task set")
        self._episode_seed = self.default_seed
        self._initialization_seed = self._seed_for_initialization(self.default_seed)
        self.last_planned_target_position = None
        self._transition_start_position = np.zeros(3, dtype=np.float64)
        self._transition_target_position = np.zeros(3, dtype=np.float64)
        self._transition_steps = 0
        self._transition_step_index = 0

    @property
    def trajectory_length(self):
        return self.reference.trajectory_length

    def _reconstruct_source_mocap_positions(self):
        positions = np.empty(
            (self.reference.trajectory_length + 1, 3), dtype=np.float64
        )
        positions[0] = self.reference.initial_mocap_position
        for index, action in enumerate(self.reference.actions):
            positions[index + 1] = np.clip(
                positions[index]
                + np.clip(action[:3], -1.0, 1.0)
                * float(self.env.action_scale),
                self.env.mocap_low,
                self.env.mocap_high,
            )
        return positions

    @property
    def reference_done(self):
        return self.reference_cursor >= self.trajectory_length

    @property
    def observation_dim(self):
        # live, reference, delta, reference action, clock, phase, residual, anchor deltas
        return (
            3 * self.reference.observation_dimension
            + self.reference.actions.shape[1]
            + 1
            + len(self.reference.phase_names)
            + 3
            + 3 * len(self.reference.source_anchor_positions)
        )

    def _seed_for_initialization(self, episode_seed):
        """Namespace episode seeds by task-set seed without cycling MT1 tasks."""
        return int(
            (int(episode_seed) + int(self.task_set_seed) * 1_000_003) % (2**32)
        )

    def reset(self, seed: Optional[int] = None):
        seed = self.default_seed if seed is None else int(seed)
        self._episode_seed = seed
        self._initialization_seed = self._seed_for_initialization(seed)
        if not self.fresh_initializations:
            self._task_index = seed % len(self.benchmark.train_tasks)
            self._initialization_seed = seed
        self.env.seed(self._initialization_seed)
        self.env.set_task(self.benchmark.train_tasks[self._task_index])
        if self.fresh_initializations:
            # MetaWorld reset() calls reset_model() twice. Sampling while it is
            # unfrozen would therefore install two different rand_vec values
            # in one reset and leave observations / MuJoCo transforms out of
            # sync. Sample and validate one task-specific rand_vec first, then
            # freeze it so both reset_model() calls reproduce that same state,
            # exactly as they do for a serialized benchmark Task.
            self.env._freeze_rand_vec = False
            self.env.seeded_rand_vec = True
            self.env.reset_model()
            if self.env._last_rand_vec is None:
                raise RuntimeError("MetaWorld reset_model did not sample rand_vec")
            self.env._freeze_rand_vec = True
        observation, _ = self.env.reset(seed=self._initialization_seed)
        # Observation-backed anchors must be sampled from the scene that was
        # just reset.  Leaving this assignment below the anchor loop makes a
        # fresh replay use the source demonstration's anchors and makes a
        # reused replay lag one episode behind.
        self.last_env_observation = np.asarray(observation, dtype=np.float64)
        self.live_anchor_positions = {
            name: self._live_entity_position(spec)
            for name, spec in self.reference.anchor_specs.items()
        }
        self.initial_live_anchor_positions = {
            name: position.copy()
            for name, position in self.live_anchor_positions.items()
        }
        self.phase_anchor_displacements = [
            {} for _ in self.reference.phase_names
        ]
        self.phase_reference_start_indices.fill(0)
        self.reference_cursor = 0
        self.current_phase_index = -1
        self.current_reference_end = 0
        self.held_plan_action.fill(0.0)
        self.last_info = {}
        self.control_steps = 0
        self.goal_achieved_steps = 0
        self.ever_succeeded = False
        self._tracking_errors = []
        self._smoothed_tracking_action.fill(0.0)
        self._previous_arm_action = None
        self._previous_gripper_action = None
        self.last_planned_target_position = None
        self._transition_steps = 0
        self._transition_step_index = 0
        return self.policy_observation()

    def set_phase_target_plan(
        self, phase_index, plan_action, arm_index=0, reference_end_index=None
    ):
        if int(arm_index) != 0:
            raise IndexError("Meta-World replay has one arm")
        previous_phase_index = self.current_phase_index
        phase_index = int(phase_index)
        if not 0 <= phase_index < len(self.reference.phase_names):
            raise IndexError("phase index out of range")
        plan = np.zeros(3) if plan_action is None else np.asarray(plan_action, dtype=np.float64).reshape(3)
        self.current_phase_index = phase_index
        self.held_plan_action = np.clip(plan, -1.0, 1.0)
        self.phase_reference_start_indices[phase_index] = self.reference_cursor
        self.phase_anchor_displacements[phase_index] = (
            self._sample_phase_anchor_displacements(phase_index)
        )
        self.current_reference_end = (
            self.trajectory_length if reference_end_index is None else int(reference_end_index)
        )
        self._transition_steps = 0
        self._transition_step_index = 0
        if (
            self.interpolate_phase_transitions
            and previous_phase_index >= 0
            and self.last_planned_target_position is not None
        ):
            target = self._target_control_position(
                self.reference_cursor, use_next=False
            )
            distance = float(
                np.linalg.norm(target - self.last_planned_target_position)
            )
            if distance > 1e-12:
                self._transition_start_position = (
                    self.last_planned_target_position.copy()
                )
                self._transition_target_position = target.copy()
                self._transition_steps = max(
                    1, int(np.ceil(distance / self.transition_pos_step_size))
                )

    def _live_entity_position(self, spec):
        kind, name = str(spec["kind"]), str(spec["name"])
        if kind == "body":
            return np.asarray(self.env.data.body(name).xpos, dtype=np.float64).copy()
        if kind == "site":
            return np.asarray(self.env.data.site(name).xpos, dtype=np.float64).copy()
        if kind == "observation":
            slices = {
                "object": slice(4, 7),
                "object2": slice(11, 14),
                "goal": slice(-3, None),
            }
            if name not in slices:
                raise ValueError("unknown observation anchor {!r}".format(name))
            return np.asarray(
                self.last_env_observation[slices[name]], dtype=np.float64
            ).copy()
        raise ValueError("anchor kind must be body, site, or observation")

    def _phase_anchor_names(self, phase_index):
        warp = self.reference.phase_warps[int(phase_index)]
        if str(warp["type"]) == "anchor":
            return (str(warp["anchor"]),)
        if str(warp["type"]) == "blend":
            return (str(warp["from"]), str(warp["to"]))
        raise ValueError("unsupported phase warp {}".format(warp["type"]))

    def _source_anchor_position(self, name, reference_index):
        positions = self.reference.source_anchor_trajectories[str(name)]
        return np.asarray(positions[int(reference_index)], dtype=np.float64)

    def _sample_phase_anchor_displacements(self, phase_index):
        displacements = {}
        for name in self._phase_anchor_names(phase_index):
            spec = self.reference.anchor_specs[name]
            sample = str(spec.get("sample", "phase_entry"))
            if sample == "initial":
                live_anchor = self.initial_live_anchor_positions[name]
                source_anchor = self._source_anchor_position(name, 0)
            elif sample == "phase_entry":
                live_anchor = self._live_entity_position(spec)
                source_anchor = self._source_anchor_position(
                    name, self.reference_cursor
                )
                self.live_anchor_positions[name] = live_anchor.copy()
            else:
                raise ValueError("anchor sample must be 'initial' or 'phase_entry'")
            displacements[name] = live_anchor - source_anchor
        return displacements

    def _anchor_displacement(self, reference_index):
        phase = max(0, self.current_phase_index)
        warp = self.reference.phase_warps[phase]
        warp_type = str(warp["type"])
        displacements = self.phase_anchor_displacements[phase]
        if warp_type == "anchor":
            name = str(warp["anchor"])
            return displacements[name]
        if warp_type != "blend":
            raise ValueError("unsupported phase warp {}".format(warp_type))
        from_name, to_name = str(warp["from"]), str(warp["to"])
        start = self.phase_reference_start_indices[phase]
        denominator = max(1, self.trajectory_length - 1 - start)
        alpha = np.clip((int(reference_index) - start) / float(denominator), 0.0, 1.0)
        from_displacement = displacements[from_name]
        to_displacement = displacements[to_name]
        return (1.0 - alpha) * from_displacement + alpha * to_displacement

    def _target_hand_position(self, index, use_next=False):
        offset = 1 if use_next else 0
        return (
            self.reference.agent_positions[index + offset]
            + self._anchor_displacement(index)
            + self.residual_pos_scale * self.held_plan_action
        )

    def _target_mocap_position(self, index, use_next=False):
        offset = 1 if use_next else 0
        return (
            self.source_mocap_positions[index + offset]
            + self._anchor_displacement(index)
            + self.residual_pos_scale * self.held_plan_action
        )

    def _target_control_position(self, index, use_next=False):
        if self.control_mode == "mocap_target":
            return self._target_mocap_position(index, use_next=use_next)
        return self._target_hand_position(index, use_next=use_next)

    @property
    def transition_active(self):
        return self._transition_step_index < self._transition_steps

    def _transition_target(self):
        fraction = (self._transition_step_index + 1) / float(
            self._transition_steps
        )
        return (
            (1.0 - fraction) * self._transition_start_position
            + fraction * self._transition_target_position
        )

    def _smooth_action(self, action, previous_attr):
        if self.action_smoothing_alpha <= 0.0:
            return action
        previous = getattr(self, previous_attr)
        if previous is None or previous.shape != action.shape:
            smoothed = action
        else:
            alpha = self.action_smoothing_alpha
            smoothed = previous + alpha * (action - previous)
        setattr(
            self,
            previous_attr,
            np.asarray(smoothed, dtype=np.float64).copy(),
        )
        return smoothed

    def policy_observation(self, active_arm_mask=None):
        index = min(self.reference_cursor, self.trajectory_length - 1)
        live = self.last_env_observation
        reference = self.reference.observations[index]
        phase = np.zeros(len(self.reference.phase_names), dtype=np.float64)
        if self.current_phase_index >= 0:
            phase[self.current_phase_index] = 1.0
        anchor_deltas = np.concatenate(
            [
                self._live_entity_position(self.reference.anchor_specs[name])
                - self._source_anchor_position(name, index)
                for name in self.reference.source_anchor_trajectories
            ]
        )
        return np.concatenate(
            [
                live,
                reference,
                live - reference,
                self.reference.actions[index],
                [self.reference_cursor / float(self.trajectory_length)],
                phase,
                self.held_plan_action,
                anchor_deltas,
            ]
        ).astype(np.float32)

    def step(self):
        if self.reference_done:
            raise RuntimeError("reference trajectory is complete")
        index = self.reference_cursor
        current_hand = np.asarray(self.env.get_endeff_pos(), dtype=np.float64)
        current_mocap = np.asarray(
            self.env.data.mocap_pos[0], dtype=np.float64
        ).copy()
        transition_active = self.transition_active
        use_next_target = self.control_mode in {"target_only", "mocap_target"}
        target_position = (
            self._transition_target()
            if transition_active
            else self._target_control_position(
                index, use_next=use_next_target
            )
        )
        action = self.reference.actions[index].copy()
        # Preserve the demonstrated feed-forward command and add only the
        # Cartesian tracking correction. This makes zero-residual source-task
        # replay exactly equal to native action replay when it is on track.
        raw_tracking_action = (
            self.tracking_gain
            * (
                target_position
                - (
                    current_mocap
                    if self.control_mode == "mocap_target"
                    else current_hand
                )
            )
            / float(self.env.action_scale)
        )
        alpha = self.tracking_correction_alpha
        if self.control_mode in {"target_only", "mocap_target"} or alpha <= 0.0:
            tracking_action = raw_tracking_action
        else:
            tracking_action = (
                self._smoothed_tracking_action
                + alpha * (raw_tracking_action - self._smoothed_tracking_action)
            )
            self._smoothed_tracking_action = tracking_action.copy()
        if transition_active or self.control_mode in {"target_only", "mocap_target"}:
            action[:3] = tracking_action
        else:
            action[:3] += tracking_action
        action[:3] = self._smooth_action(action[:3], "_previous_arm_action")
        action[3:] = self._smooth_action(
            action[3:], "_previous_gripper_action"
        )
        action = np.clip(action, self.env.action_space.low, self.env.action_space.high).astype(np.float32)
        observation, reward, terminated, truncated, info = self.env.step(action)
        next_target = (
            target_position
            if transition_active
            else self._target_control_position(index, use_next=True)
        )
        achieved_control_position = (
            np.asarray(self.env.data.mocap_pos[0], dtype=np.float64)
            if self.control_mode == "mocap_target"
            else np.asarray(observation[:3], dtype=np.float64)
        )
        self._tracking_errors.append(
            float(np.linalg.norm(next_target - achieved_control_position))
        )
        self.last_env_observation = np.asarray(observation, dtype=np.float64)
        self.last_info = dict(info)
        achieved = bool(info.get("success", False))
        self.goal_achieved_steps += int(achieved)
        self.ever_succeeded = self.ever_succeeded or achieved
        self.control_steps += 1
        self.last_planned_target_position = next_target.copy()
        if transition_active:
            self._transition_step_index += 1
        else:
            self.reference_cursor += 1
        done = bool(terminated or truncated or self.reference_done)
        return self.policy_observation(), float(reward), done, {
            **info,
            "goal_achieved": achieved,
            "transition_active": transition_active,
            "reference_advanced": not transition_active,
        }

    def terminal_success(self):
        return bool(self.ever_succeeded)

    def episode_diagnostics(self):
        return {
            "control_steps": self.control_steps,
            "replay_goal_achieved_steps": self.goal_achieved_steps,
            "task_index": self._task_index,
            "task_set_seed": self.task_set_seed,
            "fresh_initializations": self.fresh_initializations,
            "episode_seed": self._episode_seed,
            "initialization_seed": self._initialization_seed,
            "tracking_position_error_mean": float(np.mean(self._tracking_errors)) if self._tracking_errors else 0.0,
            "tracking_position_error_max": float(np.max(self._tracking_errors)) if self._tracking_errors else 0.0,
            "final_obj_to_target": float(self.last_info.get("obj_to_target", np.nan)),
            "transition_steps": self.control_steps - self.reference_cursor,
        }

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


# Backward-compatible name retained for the already-created pick-place scripts.
MetaWorldPickPlaceReplay = MetaWorldReplay
