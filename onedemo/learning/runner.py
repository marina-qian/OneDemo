"""Backend-neutral orchestration for Option-PPO training updates."""

from dataclasses import dataclass
import time
from typing import Any, Callable, Dict, Mapping, Sequence

import numpy as np
import torch

from onedemo.learning.option_rollout import (
    FlatDecisionBatch,
    flatten_decision_rollouts,
    phase_duration_stats,
)
from onedemo.learning.training_schedule import (
    active_train_component,
    alternating_schedule_counts,
    exploration_epsilon,
    frozen_residual_rollout_mode,
    set_component_requires_grad,
)


@dataclass(frozen=True)
class TrainingRolloutRequest:
    """Simulator-independent inputs for one training collection batch."""

    update: int
    episodes: int
    commit_steps: int
    epsilon: float
    active_component: str
    frozen_residual_mode: str
    uniform_residual_exploration: bool
    residual_explore_scale: float
    use_milestone_rewards: bool
    use_goal_occupancy_reward: bool
    terminal_success_weight: float


@dataclass(frozen=True)
class TrainingUpdateResult:
    """Outputs from one collection, batching, and PPO update cycle."""

    request: TrainingRolloutRequest
    global_step: int
    rollouts: Sequence[Any]
    batch: FlatDecisionBatch
    losses: Mapping[str, float]
    metrics: Mapping[str, float]
    success: float
    residual_mean_abs: float
    distinct_initializations: int
    segmentation_updates: int
    warp_updates: int
    steps_per_second: float


def unique_initialization_count(rollouts):
    """Count distinct boundary observations to expose duplicated reset streams."""
    if not rollouts:
        return 0
    initial_observations = np.stack(
        [rollout.observations[0] for rollout in rollouts], axis=0
    )
    return int(
        np.unique(np.round(initial_observations, decimals=6), axis=0).shape[0]
    )


def duration_training_metrics(manager, batch, commit_steps):
    """Summarize behavior-policy confidence and sampled training durations."""
    active = batch.masks > 0.5
    if not bool(active.any()):
        return {
            "train/duration_top1_probability_mean": float("nan"),
            "train/duration_sampled_steps_mean": float("nan"),
        }

    with torch.no_grad():
        duration_dist = manager.duration_dist(
            batch.observations[active],
            batch.arm_ids[active],
            batch.demo_ids[active],
        )
        logits = duration_dist.logits
        valid_bins = batch.valid_duration_bins[active].long().clamp(
            min=1, max=logits.shape[-1]
        )
        bin_ids = torch.arange(logits.shape[-1], device=logits.device)
        valid_mask = bin_ids.unsqueeze(0) < valid_bins.unsqueeze(-1)
        probabilities = torch.softmax(
            logits.masked_fill(~valid_mask, -torch.inf), dim=-1
        )
        top1_probability_mean = probabilities.amax(dim=-1).mean()

    sampled_steps = (
        batch.durations[active].float() + 1.0
    ) * float(commit_steps)
    return {
        "train/duration_top1_probability_mean": float(
            top1_probability_mean.item()
        ),
        "train/duration_sampled_steps_mean": float(sampled_steps.mean().item()),
    }


def episode_diagnostic_metrics(rollouts):
    keys = sorted(
        {
            key
            for rollout in rollouts
            for key in getattr(rollout, "episode_diagnostics", {})
        }
    )
    failed = [rollout for rollout in rollouts if not rollout.terminal_success]
    metrics = {}
    for key in keys:
        raw_values = [
            getattr(rollout, "episode_diagnostics", {}).get(key, 0.0)
            for rollout in rollouts
        ]
        # Step-level and backend-specific diagnostics may include vectors.
        # Only scalar values belong in aggregate training metrics.
        if any(np.asarray(value).ndim != 0 for value in raw_values):
            continue
        all_values = [float(value) for value in raw_values]
        failed_values = [
            float(getattr(rollout, "episode_diagnostics", {}).get(key, 0.0))
            for rollout in failed
        ]
        metrics[key] = (
            float(np.mean(all_values)) if all_values else float("nan"),
            float(np.mean(failed_values)) if failed_values else float("nan"),
        )
    return metrics


def episode_diagnostic_summary(rollouts):
    diagnostics = episode_diagnostic_metrics(rollouts)
    if not diagnostics:
        return "unavailable"
    failed_count = sum(not rollout.terminal_success for rollout in rollouts)
    parts = []
    for key, (all_mean, failed_mean) in diagnostics.items():
        if key.startswith("ever_") or "grasped_and_lifted" in key:
            all_count = sum(
                float(
                    getattr(rollout, "episode_diagnostics", {}).get(key, 0.0)
                )
                >= 0.5
                for rollout in rollouts
            )
            failed_hits = sum(
                float(
                    getattr(rollout, "episode_diagnostics", {}).get(key, 0.0)
                )
                >= 0.5
                for rollout in rollouts
                if not rollout.terminal_success
            )
            parts.append(
                "{}:all={}/{}({:.3f})/failed={}/{}({:.3f})".format(
                    key,
                    all_count,
                    len(rollouts),
                    all_mean,
                    failed_hits,
                    failed_count,
                    failed_mean,
                )
            )
        else:
            parts.append(
                "{}:all_mean={:.4f}/failed_mean={:.4f}".format(
                    key, all_mean, failed_mean
                )
            )
    return ",".join(parts)


def milestone_reward_metrics(rollouts):
    if not rollouts:
        return {}, []
    names = sorted(
        {
            name
            for rollout in rollouts
            for name in getattr(rollout, "milestones", {})
        }
    )
    rates = {
        name: float(
            np.mean(
                [
                    bool(getattr(rollout, "milestones", {}).get(name, False))
                    for rollout in rollouts
                ]
            )
        )
        for name in names
    }
    max_decisions = max(rollout.max_decisions for rollout in rollouts)
    phase_rewards = []
    for phase_index in range(max_decisions):
        values = [
            float(rollout.phase_rewards[phase_index])
            for rollout in rollouts
            if rollout.masks[phase_index] > 0.5
        ]
        phase_rewards.append(float(np.mean(values)) if values else 0.0)
    return rates, phase_rewards


def milestone_reward_summary(rollouts):
    rates, phase_rewards = milestone_reward_metrics(rollouts)
    rate_text = ",".join(
        "{}:{:.3f}".format(name, rate) for name, rate in rates.items()
    )
    phase_text = ",".join(
        "p{}:{:.3f}".format(index, reward)
        for index, reward in enumerate(phase_rewards)
    )
    return "milestones={} phase_rewards={}".format(
        rate_text if rate_text else "none", phase_text
    )


def wilson_interval(successes, total, z=1.959963984540054):
    """Return a Wilson score interval for a Bernoulli success rate."""
    total = int(total)
    if total <= 0:
        return float("nan"), float("nan")
    probability = float(successes) / total
    z_squared = z * z
    denominator = 1.0 + z_squared / total
    center = (probability + z_squared / (2.0 * total)) / denominator
    radius = (
        z
        * np.sqrt(
            probability * (1.0 - probability) / total
            + z_squared / (4.0 * total * total)
        )
        / denominator
    )
    return center - radius, center + radius


class OptionPPOTrainingRunner(object):
    """Run shared Option-PPO updates using a backend-provided collector."""

    def __init__(
        self,
        agent,
        args,
        trajectory_length,
        collect_rollouts: Callable,
        device="cpu",
        clock=None,
    ):
        self.agent = agent
        self.args = args
        self.trajectory_length = int(trajectory_length)
        if self.trajectory_length <= 0:
            raise ValueError("trajectory_length must be positive")
        if not callable(collect_rollouts):
            raise TypeError("collect_rollouts must be callable")
        self.collect_rollouts = collect_rollouts
        self.device = device
        self.clock = clock or time.monotonic
        self.start_time = self.clock()
        self.global_step = 0
        self.last_update = 0

    def _request(self, update):
        component = active_train_component(self.args, update)
        return TrainingRolloutRequest(
            update=update,
            episodes=int(self.args.episodes_per_update),
            commit_steps=int(self.args.commit_steps),
            epsilon=float(exploration_epsilon(self.args, update)),
            active_component=component,
            frozen_residual_mode=frozen_residual_rollout_mode(
                self.args, update, component
            ),
            uniform_residual_exploration=bool(self.args.residual_explore),
            residual_explore_scale=float(self.args.residual_explore_scale),
            use_milestone_rewards=bool(
                getattr(self.args, "task_reward", False)
                or (
                    getattr(self.args, "warp_task_reward", False)
                    and component == "warp"
                )
            ),
            use_goal_occupancy_reward=bool(
                getattr(self.args, "goal_occupancy_reward", False)
            ),
            terminal_success_weight=float(self.args.task_reward_success_weight),
        )

    def run_update(self, update):
        update = int(update)
        expected_update = self.last_update + 1
        if update != expected_update:
            raise ValueError(
                "updates must be sequential; expected {}, got {}".format(
                    expected_update, update
                )
            )
        request = self._request(update)
        set_component_requires_grad(self.agent, request.active_component)
        if self.args.anneal_lr:
            learning_rate = self.args.learning_rate * (
                1.0 - (update - 1) / float(self.args.num_updates)
            )
            for parameter_group in self.agent.optimizer.param_groups:
                parameter_group["lr"] = learning_rate

        rollouts = tuple(self.collect_rollouts(self.agent.manager, request))
        if len(rollouts) != request.episodes:
            raise ValueError(
                "collector returned {} rollouts for {} requested episodes".format(
                    len(rollouts), request.episodes
                )
            )
        # Replay backends may execute controller-only transition steps while
        # intentionally pausing reference time. Count the simulator control
        # steps when reported, falling back to the reference horizon for older
        # backends and synthetic tests.
        executed_control_steps = [
            getattr(rollout, "episode_diagnostics", {}).get("control_steps")
            for rollout in rollouts
        ]
        if all(value is not None for value in executed_control_steps):
            self.global_step += int(sum(executed_control_steps))
        else:
            self.global_step += request.episodes * self.trajectory_length
        batch = flatten_decision_rollouts(
            rollouts, device=self.device, normalize_advantages=True
        )
        duration_metrics = duration_training_metrics(
            self.agent.manager, batch, request.commit_steps
        )
        residuals = batch.residuals if self.args.residual_dim > 0 else None
        residual_log_probs = (
            batch.residual_log_probs if self.args.residual_dim > 0 else None
        )
        losses = self.agent.update(
            global_step=self.global_step,
            flat_obs=batch.observations,
            flat_demo_ids=batch.demo_ids,
            flat_arm_ids=batch.arm_ids,
            flat_trans=batch.transform_ids,
            flat_dur=batch.durations,
            flat_res=residuals,
            flat_sched_logp=batch.schedule_log_probs,
            flat_res_logp=residual_log_probs,
            flat_returns=batch.returns,
            flat_adv=batch.advantages,
            flat_mask=batch.masks,
            flat_duration_valid_bins=batch.valid_duration_bins,
            schedule_logp_mode="duration",
            train_component_override=request.active_component,
        )

        success = float(np.mean([item.terminal_success for item in rollouts]))
        success_stderr = float(
            np.sqrt(max(success * (1.0 - success), 0.0) / len(rollouts))
        )
        active_residuals = batch.residuals[batch.masks > 0.5]
        residual_mean_abs = (
            float(active_residuals.abs().mean().item())
            if active_residuals.numel() > 0
            else 0.0
        )
        distinct_initializations = unique_initialization_count(rollouts)
        diagnostic_metrics = episode_diagnostic_metrics(rollouts)
        goal_steps = [
            float(
                getattr(rollout, "episode_diagnostics", {}).get(
                    "replay_goal_achieved_steps", 0.0
                )
            )
            for rollout in rollouts
        ]
        normalization_horizon = getattr(self.args, "max_control_steps", None)
        milestone_rates, mean_phase_rewards = milestone_reward_metrics(rollouts)
        if self.args.train_component == "alternating":
            segmentation_updates, warp_updates = alternating_schedule_counts(
                self.args, update
            )
        else:
            segmentation_updates, warp_updates = 0, 0
        elapsed = max(self.clock() - self.start_time, 1e-6)
        steps_per_second = self.global_step / elapsed
        metrics: Dict[str, float] = {
            "charts/success": success,
            "charts/eps": request.epsilon,
            "charts/SPS": steps_per_second,
            "train/success": success,
            "train/success_stderr": success_stderr,
            "train/explore_eps": request.epsilon,
            "train/active_component": (
                1.0 if request.active_component == "warp" else 0.0
            ),
            "train/alternating_seg_updates_active": segmentation_updates,
            "train/alternating_warp_updates_active": warp_updates,
            "train/frozen_residual_rollout_mode": (
                1.0 if request.frozen_residual_mode == "sample" else 0.0
            ),
            "train/residual_mean_abs_norm": residual_mean_abs,
            "train/distinct_initializations": distinct_initializations,
            "train/normalized_return": (
                100.0 * float(np.mean(goal_steps)) / float(normalization_horizon)
                if normalization_horizon
                else float("nan")
            ),
            "task_reward/objective_active": float(
                request.use_milestone_rewards
                or request.use_goal_occupancy_reward
            ),
            "goal_occupancy_reward/objective_active": float(
                request.use_goal_occupancy_reward
            ),
            "task_reward/terminal_success_contribution": (
                request.terminal_success_weight * success
                if request.use_milestone_rewards
                else success
            ),
        }
        metrics.update(duration_metrics)
        metrics.update(phase_duration_stats(rollouts, request.commit_steps))
        for key, (all_value, failed_value) in diagnostic_metrics.items():
            metrics["train/diagnostic/{}".format(key)] = all_value
            if np.isfinite(failed_value):
                metrics[
                    "train/diagnostic_failed/{}".format(key)
                ] = failed_value
        for name, rate in milestone_rates.items():
            metrics["task_reward/{}_rate".format(name)] = rate
        for phase_index, reward in enumerate(mean_phase_rewards):
            metrics[
                "task_reward/phase{}_reward".format(phase_index)
            ] = reward

        self.last_update = update
        return TrainingUpdateResult(
            request=request,
            global_step=self.global_step,
            rollouts=rollouts,
            batch=batch,
            losses=dict(losses),
            metrics=metrics,
            success=success,
            residual_mean_abs=residual_mean_abs,
            distinct_initializations=distinct_initializations,
            segmentation_updates=segmentation_updates,
            warp_updates=warp_updates,
            steps_per_second=steps_per_second,
        )

    def run_updates(self):
        """Yield completed updates without retaining rollout batches."""
        while self.last_update < int(self.args.num_updates):
            yield self.run_update(self.last_update + 1)
