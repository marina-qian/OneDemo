"""Simulator-independent Option-PPO learning components."""

from onedemo.learning.option_ppo import OptionPPOAgent, PhaseManager
from onedemo.learning.option_rollout import (
    DecisionRolloutBuffer,
    FlatDecisionBatch,
    collect_option_rollout,
    flatten_decision_rollouts,
    phase_duration_stats,
    phase_duration_summary,
    remaining_duration_dist,
)
from onedemo.learning.training_schedule import (
    active_train_component,
    alternating_schedule_counts,
    exploration_epsilon,
    frozen_residual_rollout_mode,
    set_component_requires_grad,
    validate_training_schedule,
)
from onedemo.learning.runner import (
    OptionPPOTrainingRunner,
    TrainingRolloutRequest,
    TrainingUpdateResult,
    duration_training_metrics,
    episode_diagnostic_metrics,
    episode_diagnostic_summary,
    milestone_reward_metrics,
    milestone_reward_summary,
    unique_initialization_count,
    wilson_interval,
)
from onedemo.learning.gpu_scheduler import (
    BatchedBimanualScheduler,
    BatchedDecisionContext,
)
from onedemo.learning.gpu_manager import (
    BatchedManagerDecision,
    batched_manager_forward,
)
from onedemo.learning.gpu_warp import (
    BatchedPhaseWarpState,
    BatchedWarpSnapshot,
)

__all__ = [
    "OptionPPOAgent",
    "PhaseManager",
    "DecisionRolloutBuffer",
    "FlatDecisionBatch",
    "collect_option_rollout",
    "flatten_decision_rollouts",
    "phase_duration_stats",
    "phase_duration_summary",
    "remaining_duration_dist",
    "active_train_component",
    "alternating_schedule_counts",
    "exploration_epsilon",
    "frozen_residual_rollout_mode",
    "set_component_requires_grad",
    "validate_training_schedule",
    "OptionPPOTrainingRunner",
    "TrainingRolloutRequest",
    "TrainingUpdateResult",
    "duration_training_metrics",
    "episode_diagnostic_metrics",
    "episode_diagnostic_summary",
    "milestone_reward_metrics",
    "milestone_reward_summary",
    "unique_initialization_count",
    "wilson_interval",
    "BatchedBimanualScheduler",
    "BatchedDecisionContext",
    "BatchedManagerDecision",
    "batched_manager_forward",
    "BatchedPhaseWarpState",
    "BatchedWarpSnapshot",
]
