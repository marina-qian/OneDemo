"""Simulator-independent rollout collection for constrained Option-PPO."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.distributions import Categorical


def remaining_duration_dist(duration_logits, reference_cursor, horizon, commit_steps):
    """Mask duration bins to choices that fit in the remaining reference."""
    commit_steps = int(commit_steps)
    if commit_steps <= 0:
        raise ValueError("commit_steps must be positive")
    remaining_steps = max(1, int(horizon) - int(reference_cursor))
    valid_bins = min(
        duration_logits.shape[-1],
        max(1, remaining_steps // commit_steps),
    )
    masked_logits = duration_logits.clone()
    masked_logits[..., valid_bins:] = -torch.inf
    valid_counts = torch.full(
        duration_logits.shape[:-1],
        valid_bins,
        dtype=torch.long,
        device=duration_logits.device,
    )
    return Categorical(logits=masked_logits), valid_counts


@dataclass
class FlatDecisionBatch:
    observations: torch.Tensor
    demo_ids: torch.Tensor
    arm_ids: torch.Tensor
    phase_ids: torch.Tensor
    transform_ids: torch.Tensor
    durations: torch.Tensor
    residuals: torch.Tensor
    schedule_log_probs: torch.Tensor
    residual_log_probs: torch.Tensor
    values: torch.Tensor
    valid_duration_bins: torch.Tensor
    masks: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor


class DecisionRolloutBuffer(object):
    """Fixed-size, padded phase-decision buffer for one episode."""

    def __init__(self, max_decisions, obs_dim, residual_dim):
        self.max_decisions = int(max_decisions)
        self.obs_dim = int(obs_dim)
        self.residual_dim = int(residual_dim)
        if self.max_decisions <= 0 or self.obs_dim <= 0:
            raise ValueError("max_decisions and obs_dim must be positive")
        self.observations = np.zeros(
            (self.max_decisions, self.obs_dim), dtype=np.float32
        )
        self.arm_ids = np.zeros(self.max_decisions, dtype=np.int64)
        self.demo_ids = np.zeros(self.max_decisions, dtype=np.int64)
        self.phase_ids = np.zeros(self.max_decisions, dtype=np.int64)
        self.transform_ids = np.zeros(self.max_decisions, dtype=np.int64)
        self.durations = np.zeros(self.max_decisions, dtype=np.int64)
        self.residuals = np.zeros(
            (self.max_decisions, self.residual_dim), dtype=np.float32
        )
        self.schedule_log_probs = np.zeros(
            self.max_decisions, dtype=np.float32
        )
        self.residual_log_probs = np.zeros(
            self.max_decisions, dtype=np.float32
        )
        self.values = np.zeros(self.max_decisions, dtype=np.float32)
        self.valid_duration_bins = np.ones(
            self.max_decisions, dtype=np.int64
        )
        self.masks = np.zeros(self.max_decisions, dtype=np.float32)
        self.returns = np.zeros(self.max_decisions, dtype=np.float32)
        self.advantages = np.zeros(self.max_decisions, dtype=np.float32)
        self.phase_rewards = np.zeros(self.max_decisions, dtype=np.float32)
        self.num_decisions = 0
        self.terminal_success = 0.0
        self.episode_diagnostics = {}
        self.milestones = {}

    def add(
        self,
        observation,
        arm_id,
        phase_id,
        transform_id,
        duration,
        residual,
        schedule_log_prob,
        residual_log_prob,
        value,
        valid_duration_bins,
        demo_id=0,
    ):
        if self.num_decisions >= self.max_decisions:
            raise RuntimeError("decision rollout buffer is full")
        slot = self.num_decisions
        observation = np.asarray(observation, dtype=np.float32).reshape(-1)
        if observation.shape != (self.obs_dim,):
            raise ValueError(
                "expected observation shape ({},), got {}".format(
                    self.obs_dim, observation.shape
                )
            )
        self.observations[slot] = observation
        self.arm_ids[slot] = int(arm_id)
        self.demo_ids[slot] = int(demo_id)
        self.phase_ids[slot] = int(phase_id)
        self.transform_ids[slot] = int(transform_id)
        self.durations[slot] = int(duration)
        if self.residual_dim > 0:
            if residual is None:
                raise ValueError("residual action is required")
            self.residuals[slot] = np.asarray(
                residual, dtype=np.float32
            ).reshape(self.residual_dim)
        self.schedule_log_probs[slot] = float(schedule_log_prob)
        self.residual_log_probs[slot] = float(residual_log_prob)
        self.values[slot] = float(value)
        self.valid_duration_bins[slot] = int(valid_duration_bins)
        self.masks[slot] = 1.0
        self.num_decisions += 1

    def finalize_terminal_success(self, success):
        """Copy terminal success backward to every active phase decision."""
        self.terminal_success = float(bool(success))
        active = self.masks > 0.5
        self.returns[active] = self.terminal_success
        self.advantages[active] = self.returns[active] - self.values[active]
        return self

    def finalize_milestone_returns(self, success, success_weight=2.0):
        """Use RoboDex's undiscounted phase return-to-go reward semantics."""
        self.terminal_success = float(bool(success))
        running = self.terminal_success * float(success_weight)
        for slot in range(self.max_decisions - 1, -1, -1):
            if self.masks[slot] > 0.5:
                running = float(self.phase_rewards[slot]) + running
                self.returns[slot] = running
                self.advantages[slot] = running - self.values[slot]
        return self

    def finalize_goal_occupancy_returns(self, success):
        """Use undiscounted per-control-step goal occupancy return-to-go."""
        self.terminal_success = float(bool(success))
        running = 0.0
        for slot in range(self.max_decisions - 1, -1, -1):
            if self.masks[slot] > 0.5:
                running = float(self.phase_rewards[slot]) + running
                self.returns[slot] = running
                self.advantages[slot] = running - self.values[slot]
        return self


def collect_option_rollout(
    replay,
    manager,
    commit_steps,
    device="cpu",
    greedy=False,
    epsilon=0.0,
    active_component="auto",
    frozen_residual_mode="mean",
    uniform_residual_exploration=False,
    residual_explore_scale=0.5,
    use_milestone_rewards=False,
    use_goal_occupancy_reward=False,
    terminal_success_weight=2.0,
    frame_callback=None,
    reset_seed=None,
):
    """Collect a shared-timeline, independently segmented multi-arm rollout."""
    if active_component not in {"auto", "segmentation", "warp"}:
        raise ValueError(
            "active_component must be 'auto', 'segmentation', or 'warp'"
        )
    if frozen_residual_mode not in {"mean", "sample"}:
        raise ValueError("frozen_residual_mode must be 'mean' or 'sample'")
    epsilon = float(epsilon)
    if epsilon < 0.0 or epsilon > 1.0:
        raise ValueError("epsilon must be in [0, 1]")
    residual_explore_scale = float(residual_explore_scale)
    if residual_explore_scale < 0.0:
        raise ValueError("residual_explore_scale must be non-negative")
    if use_milestone_rewards and use_goal_occupancy_reward:
        raise ValueError(
            "milestone rewards and goal-occupancy reward are mutually exclusive"
        )

    device = torch.device(device)
    commit_steps = int(commit_steps)
    if commit_steps <= 0:
        raise ValueError("commit_steps must be positive")
    manager = manager.to(device)
    manager.eval()
    observation = (
        replay.reset()
        if reset_seed is None
        else replay.reset(seed=int(reset_seed))
    )
    demo_id = int(getattr(replay, "selected_demo_index", 0))
    num_demo_ids = int(getattr(manager, "num_demo_ids", 0))
    if num_demo_ids > 0 and not 0 <= demo_id < num_demo_ids:
        raise IndexError(
            "replay selected demo id {} outside manager range [0, {})".format(
                demo_id, num_demo_ids
            )
        )
    if frame_callback is not None:
        frame_callback(replay)
    phase_sequences = getattr(replay.reference, "phase_sequences", None)
    if phase_sequences is None:
        phase_sequences = (tuple(replay.reference.phase_sequence),)
    else:
        phase_sequences = tuple(tuple(sequence) for sequence in phase_sequences)
    num_arms = len(phase_sequences)
    if int(getattr(manager, "num_arms", 1)) != num_arms:
        raise ValueError(
            "manager has {} arms but reference has {}".format(
                getattr(manager, "num_arms", 1), num_arms
            )
        )
    buffer = DecisionRolloutBuffer(
        max_decisions=sum(len(sequence) for sequence in phase_sequences),
        obs_dim=replay.observation_dim,
        residual_dim=manager.residual_dim,
    )
    horizon = replay.trajectory_length
    if any(not sequence for sequence in phase_sequences):
        raise ValueError("every arm must contain at least one phase")
    phase_indices = np.full(num_arms, -1, dtype=np.int64)
    phase_ends = np.zeros(num_arms, dtype=np.int64)
    milestone_seen = {}
    get_milestones = getattr(replay, "reward_milestones", None)
    if use_milestone_rewards and get_milestones is None:
        raise RuntimeError(
            "milestone rewards require replay.reward_milestones()"
        )

    while not replay.reference_done:
        active_arm_mask = np.asarray(
            [
                phase_ends[arm_index] == replay.reference_cursor
                and phase_indices[arm_index] + 1 < len(phase_sequences[arm_index])
                for arm_index in range(num_arms)
            ],
            dtype=bool,
        )
        if np.any(active_arm_mask):
            policy_observation = getattr(replay, "policy_observation", None)
            if policy_observation is not None:
                try:
                    observation = policy_observation(active_arm_mask)
                except TypeError:
                    observation = policy_observation()
            observation_tensor = torch.as_tensor(
                observation, dtype=torch.float32, device=device
            ).unsqueeze(0)
            for arm_index in np.flatnonzero(active_arm_mask):
                phase_id = int(phase_indices[arm_index] + 1)
                transform_id = int(phase_sequences[arm_index][phase_id])
                remaining_steps = horizon - replay.reference_cursor
                remaining_phases = len(phase_sequences[arm_index]) - phase_id - 1
                reserved_steps = max(0, remaining_phases - 1) * commit_steps + (
                    1 if remaining_phases > 0 else 0
                )
                available_steps = remaining_steps - reserved_steps
                is_final_phase = remaining_phases == 0
                minimum_steps = 1 if is_final_phase else commit_steps
                if available_steps < minimum_steps:
                    raise RuntimeError(
                        "reference is too short for arm {} phase program".format(
                            arm_index
                        )
                    )
                arm_tensor = torch.full(
                    (1,), int(arm_index), dtype=torch.long, device=device
                )
                demo_tensor = torch.full(
                    (1,), demo_id, dtype=torch.long, device=device
                )
                with torch.no_grad():
                    duration_dist_unmasked = manager.duration_dist(
                        observation_tensor, arm_tensor, demo_tensor
                    )
                    _, _, value = manager.dists(
                        observation_tensor, arm_tensor, demo_tensor
                    )
                    duration_dist, valid_counts = remaining_duration_dist(
                        duration_dist_unmasked.logits,
                        replay.reference_cursor,
                        replay.reference_cursor + available_steps,
                        commit_steps,
                    )
                    greedy_duration = duration_dist.logits.argmax(dim=-1)
                    sampled_duration = duration_dist.sample()
                    explore = (
                        False
                        if greedy
                        else bool(torch.rand((), device=device).item() < epsilon)
                    )
                    if greedy or active_component == "warp":
                        duration = greedy_duration
                    elif explore:
                        duration = torch.randint(
                            low=0,
                            high=int(valid_counts.item()),
                            size=(1,),
                            device=device,
                        )
                    else:
                        duration = sampled_duration
                    schedule_log_prob = duration_dist.log_prob(duration)
                    if manager.residual_dim > 0:
                        transform_tensor = torch.full(
                            (1,),
                            transform_id,
                            dtype=torch.long,
                            device=device,
                        )
                        residual_dist = manager.residual_dist(
                            observation_tensor, transform_tensor, demo_tensor
                        )
                        if greedy or (
                            active_component == "segmentation"
                            and frozen_residual_mode == "mean"
                        ):
                            residual = residual_dist.mean
                        else:
                            residual = residual_dist.sample()
                        if (
                            not greedy
                            and active_component != "segmentation"
                            and uniform_residual_exploration
                            and explore
                        ):
                            residual = torch.empty_like(residual).uniform_(
                                -residual_explore_scale,
                                residual_explore_scale,
                            )
                        residual_log_prob = residual_dist.log_prob(residual).sum(-1)
                    else:
                        residual = None
                        residual_log_prob = torch.zeros(1, device=device)

                duration_bin = int(duration.item())
                normalized_residual = (
                    None
                    if residual is None
                    else residual[0].detach().cpu().numpy()
                )
                buffer.add(
                    observation=observation,
                    arm_id=arm_index,
                    phase_id=phase_id,
                    transform_id=transform_id,
                    duration=duration_bin,
                    residual=normalized_residual,
                    schedule_log_prob=float(schedule_log_prob.item()),
                    residual_log_prob=float(residual_log_prob.item()),
                    value=float(value.item()),
                    valid_duration_bins=int(valid_counts.item()),
                    demo_id=demo_id,
                )
                is_final_phase = phase_id == len(phase_sequences[arm_index]) - 1
                planned_phase_end = (
                    horizon
                    if is_final_phase
                    else replay.reference_cursor
                    + (duration_bin + 1) * int(commit_steps)
                )
                try:
                    replay.set_phase_target_plan(
                        phase_index=phase_id,
                        plan_action=normalized_residual,
                        arm_index=arm_index,
                        reference_end_index=planned_phase_end,
                    )
                except TypeError:
                    if num_arms != 1:
                        raise
                    replay.set_phase_target_plan(
                        phase_index=phase_id,
                        plan_action=normalized_residual,
                    )
                phase_indices[arm_index] = phase_id
                phase_ends[arm_index] = planned_phase_end

        observation, _, done, step_info = replay.step()
        if use_goal_occupancy_reward:
            if "goal_achieved" not in step_info:
                raise RuntimeError(
                    "goal-occupancy reward requires step info['goal_achieved']"
                )
            buffer.phase_rewards[buffer.num_decisions - 1] += float(
                bool(step_info["goal_achieved"])
            )
        if use_milestone_rewards:
            milestone_flags = {
                str(name): bool(active)
                for name, active in get_milestones().items()
            }
            new_milestones = [
                name
                for name, active in milestone_flags.items()
                if active and not milestone_seen.get(name, False)
            ]
            if new_milestones:
                buffer.phase_rewards[buffer.num_decisions - 1] += float(
                    len(new_milestones)
                )
            for name, active in milestone_flags.items():
                milestone_seen[name] = bool(
                    milestone_seen.get(name, False) or active
                )
        if frame_callback is not None:
            frame_callback(replay)
        if done:
            break

    buffer.milestones = dict(milestone_seen)
    if use_goal_occupancy_reward:
        rollout = buffer.finalize_goal_occupancy_returns(
            replay.terminal_success()
        )
    elif use_milestone_rewards:
        rollout = buffer.finalize_milestone_returns(
            replay.terminal_success(), success_weight=terminal_success_weight
        )
    else:
        rollout = buffer.finalize_terminal_success(replay.terminal_success())
    get_diagnostics = getattr(replay, "episode_diagnostics", None)
    if get_diagnostics is not None:
        rollout.episode_diagnostics = dict(get_diagnostics())
    get_tracking_trace = getattr(replay, "tracking_trace", None)
    if get_tracking_trace is not None:
        rollout.tracking_trace = get_tracking_trace()
    return rollout


def flatten_decision_rollouts(rollouts, device="cpu", normalize_advantages=True):
    """Stack and flatten padded episode buffers for ``OptionPPOAgent.update``."""
    if not rollouts:
        raise ValueError("rollouts must be non-empty")
    attributes = (
        "observations",
        "demo_ids",
        "arm_ids",
        "phase_ids",
        "transform_ids",
        "durations",
        "residuals",
        "schedule_log_probs",
        "residual_log_probs",
        "values",
        "valid_duration_bins",
        "masks",
        "phase_rewards",
        "returns",
        "advantages",
    )
    stacked = {
        name: np.stack([getattr(rollout, name) for rollout in rollouts])
        for name in attributes
    }
    device = torch.device(device)
    observations = torch.as_tensor(
        stacked["observations"].reshape(-1, rollouts[0].obs_dim),
        dtype=torch.float32,
        device=device,
    )

    def tensor(name, dtype):
        value = stacked[name]
        flat_count = int(value.shape[0] * value.shape[1])
        return torch.as_tensor(
            value.reshape((flat_count,) + value.shape[2:]),
            dtype=dtype,
            device=device,
        )

    advantages = tensor("advantages", torch.float32)
    masks = tensor("masks", torch.float32)
    if normalize_advantages and bool((masks > 0.5).any()):
        active_advantages = advantages[masks > 0.5]
        if active_advantages.numel() > 1:
            normalized = (
                active_advantages - active_advantages.mean()
            ) / (active_advantages.std() + 1e-8)
            advantages = advantages.clone()
            advantages[masks > 0.5] = normalized
    return FlatDecisionBatch(
        observations=observations,
        demo_ids=tensor("demo_ids", torch.long),
        arm_ids=tensor("arm_ids", torch.long),
        phase_ids=tensor("phase_ids", torch.long),
        transform_ids=tensor("transform_ids", torch.long),
        durations=tensor("durations", torch.long),
        residuals=tensor("residuals", torch.float32),
        schedule_log_probs=tensor("schedule_log_probs", torch.float32),
        residual_log_probs=tensor("residual_log_probs", torch.float32),
        values=tensor("values", torch.float32),
        valid_duration_bins=tensor("valid_duration_bins", torch.long),
        masks=masks,
        returns=tensor("returns", torch.float32),
        advantages=advantages,
    )


def _nonfinal_phase_durations(rollouts, commit_steps):
    final_phase_by_arm = {}
    for rollout in rollouts:
        for slot in np.flatnonzero(rollout.masks > 0.5):
            arm_id = int(rollout.arm_ids[slot])
            phase_id = int(rollout.phase_ids[slot])
            final_phase_by_arm[arm_id] = max(
                phase_id, final_phase_by_arm.get(arm_id, -1)
            )
    groups = {}
    for rollout in rollouts:
        for slot in np.flatnonzero(rollout.masks > 0.5):
            arm_id = int(rollout.arm_ids[slot])
            phase_id = int(rollout.phase_ids[slot])
            if phase_id == final_phase_by_arm[arm_id]:
                continue
            groups.setdefault((arm_id, phase_id), []).append(
                (int(rollout.durations[slot]) + 1) * int(commit_steps)
            )
    return groups


def _rollout_num_arms(rollouts):
    arm_ids = {
        int(rollout.arm_ids[slot])
        for rollout in rollouts
        for slot in np.flatnonzero(rollout.masks > 0.5)
    }
    return len(arm_ids)


def phase_duration_summary(rollouts, commit_steps):
    """Summarize actual non-final phase durations for logs."""
    if not rollouts:
        return "none"
    groups = _nonfinal_phase_durations(rollouts, commit_steps)
    num_arms = _rollout_num_arms(rollouts)
    summaries = []
    for (arm_id, phase_id), durations in sorted(groups.items()):
        label = (
            "p{}".format(phase_id)
            if num_arms == 1
            else "a{}p{}".format(arm_id, phase_id)
        )
        summaries.append(
            "{}:{:.1f}[{},{}]".format(
                label,
                float(np.mean(durations)),
                min(durations),
                max(durations),
            )
        )
    return ",".join(summaries) if summaries else "none"


def phase_duration_stats(rollouts, commit_steps):
    """Return actual non-final phase-duration diagnostics."""
    stats = {}
    if not rollouts:
        return stats
    groups = _nonfinal_phase_durations(rollouts, commit_steps)
    num_arms = _rollout_num_arms(rollouts)
    for (arm_id, phase_id), durations in sorted(groups.items()):
        label = (
            "phase{}".format(phase_id)
            if num_arms == 1
            else "arm{}_phase{}".format(arm_id, phase_id)
        )
        stats["train/{}_duration_steps".format(label)] = float(
            np.mean(durations)
        )
        stats["train/{}_duration_steps_min".format(label)] = float(
            np.min(durations)
        )
        stats["train/{}_duration_steps_max".format(label)] = float(
            np.max(durations)
        )
    return stats
