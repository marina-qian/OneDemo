"""Batched Option-PPO manager decisions for GPU environment rollouts."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.distributions import Categorical

from onedemo.learning.gpu_scheduler import BatchedDecisionContext


@dataclass(frozen=True)
class BatchedManagerDecision:
    """Dense per-environment manager output; ``mask`` marks valid rows."""

    mask: torch.Tensor
    duration_bins: torch.Tensor
    residuals: torch.Tensor
    schedule_log_probs: torch.Tensor
    residual_log_probs: torch.Tensor
    values: torch.Tensor
    masked_duration_logits: torch.Tensor

    @property
    def num_decisions(self) -> int:
        return int(self.mask.sum())

    def active(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return the active ``(environment, arm)`` rows of a dense field."""

        if tensor.shape[:2] != self.mask.shape:
            raise ValueError("tensor must start with the decision [N, A] shape")
        return tensor[self.mask]


@torch.no_grad()
def batched_manager_forward(
    manager,
    observations: torch.Tensor,
    context: BatchedDecisionContext,
    *,
    greedy: bool = False,
    epsilon: float = 0.0,
    active_component: str = "auto",
    frozen_residual_mode: str = "mean",
    uniform_residual_exploration: bool = False,
    residual_explore_scale: float = 0.5,
) -> BatchedManagerDecision:
    """Choose all concurrent manager actions with one flattened forward pass.

    ``observations`` contains one shared-clock policy observation per GPU
    environment. Active arms gather their environment row, while arm IDs,
    transform IDs, and stable demo IDs come from the scheduler context.
    Duration logits are independently masked using each row's remaining valid
    bin count before sampling.
    """

    if active_component not in {"auto", "segmentation", "warp"}:
        raise ValueError(
            "active_component must be 'auto', 'segmentation', or 'warp'"
        )
    if frozen_residual_mode not in {"mean", "sample"}:
        raise ValueError("frozen_residual_mode must be 'mean' or 'sample'")
    epsilon = float(epsilon)
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be in [0, 1]")
    residual_explore_scale = float(residual_explore_scale)
    if residual_explore_scale < 0.0:
        raise ValueError("residual_explore_scale must be non-negative")

    mask = context.mask
    if mask.ndim != 2 or mask.dtype != torch.bool:
        raise ValueError("context mask must be boolean with shape [N, A]")
    num_envs, num_arms = mask.shape
    if observations.shape != (num_envs, int(manager.obs_dim)):
        raise ValueError(
            "observations must have shape [{}, {}]".format(
                num_envs, int(manager.obs_dim)
            )
        )
    if observations.device != mask.device:
        raise ValueError("observations and decision context must be on one device")
    if num_arms != int(manager.num_arms):
        raise ValueError("decision context arm count does not match manager")
    if context.demo_ids.shape != mask.shape:
        raise ValueError("context demo_ids must have shape [N, A]")
    if context.transform_ids.shape != mask.shape:
        raise ValueError("context transform_ids must have shape [N, A]")
    if context.valid_duration_bins.shape != mask.shape:
        raise ValueError("context valid_duration_bins must have shape [N, A]")

    num_bins = int(manager.num_duration_bins)
    residual_dim = int(manager.residual_dim)
    duration_bins = torch.zeros(mask.shape, dtype=torch.long, device=mask.device)
    residuals = torch.zeros(
        (*mask.shape, residual_dim), dtype=observations.dtype, device=mask.device
    )
    schedule_log_probs = torch.zeros(
        mask.shape, dtype=observations.dtype, device=mask.device
    )
    residual_log_probs = torch.zeros_like(schedule_log_probs)
    values = torch.zeros_like(schedule_log_probs)
    masked_duration_logits = torch.full(
        (*mask.shape, num_bins),
        -torch.inf,
        dtype=observations.dtype,
        device=mask.device,
    )

    active_indices = torch.nonzero(mask, as_tuple=False)
    if active_indices.numel() == 0:
        return BatchedManagerDecision(
            mask=mask,
            duration_bins=duration_bins,
            residuals=residuals,
            schedule_log_probs=schedule_log_probs,
            residual_log_probs=residual_log_probs,
            values=values,
            masked_duration_logits=masked_duration_logits,
        )

    env_ids = active_indices[:, 0]
    arm_ids = active_indices[:, 1]
    active_observations = observations.index_select(0, env_ids)
    demo_ids = context.demo_ids[mask]
    transform_ids = context.transform_ids[mask]
    valid_counts = context.valid_duration_bins[mask]
    if torch.any(valid_counts <= 0) or torch.any(valid_counts > num_bins):
        raise ValueError("active valid-duration counts must be within manager bins")

    duration_dist, residual_dist, active_values = manager.decision_dists(
        active_observations,
        arm_ids,
        transform_ids,
        demo_ids=demo_ids if int(manager.num_demo_ids) > 0 else None,
    )
    duration_logits = duration_dist.logits
    invalid_bins = (
        torch.arange(num_bins, device=mask.device)[None] >= valid_counts[:, None]
    )
    duration_logits = duration_logits.masked_fill(invalid_bins, -torch.inf)
    masked_duration_dist = Categorical(logits=duration_logits)

    greedy_duration = duration_logits.argmax(dim=-1)
    sampled_duration = masked_duration_dist.sample()
    explore = torch.zeros_like(greedy_duration, dtype=torch.bool)
    if not greedy:
        explore = torch.rand(len(active_indices), device=mask.device) < epsilon
    if greedy or active_component == "warp":
        selected_duration = greedy_duration
    elif torch.any(explore):
        uniform_duration = torch.floor(
            torch.rand(len(active_indices), device=mask.device) * valid_counts
        ).long()
        selected_duration = torch.where(
            explore, uniform_duration, sampled_duration
        )
    else:
        selected_duration = sampled_duration

    active_residuals = residuals[mask]
    active_residual_log_probs = residual_log_probs[mask]
    if residual_dist is not None:
        if greedy or (
            active_component == "segmentation" and frozen_residual_mode == "mean"
        ):
            active_residuals = residual_dist.mean
        else:
            active_residuals = residual_dist.sample()
        if (
            not greedy
            and active_component != "segmentation"
            and uniform_residual_exploration
            and torch.any(explore)
        ):
            active_residuals = active_residuals.clone()
            active_residuals[explore] = torch.empty_like(
                active_residuals[explore]
            ).uniform_(
                -residual_explore_scale,
                residual_explore_scale,
            )
        active_residual_log_probs = residual_dist.log_prob(
            active_residuals
        ).sum(dim=-1)

    duration_bins[mask] = selected_duration
    residuals[mask] = active_residuals
    schedule_log_probs[mask] = masked_duration_dist.log_prob(selected_duration)
    residual_log_probs[mask] = active_residual_log_probs
    values[mask] = active_values
    masked_duration_logits[mask] = duration_logits
    return BatchedManagerDecision(
        mask=mask,
        duration_bins=duration_bins,
        residuals=residuals,
        schedule_log_probs=schedule_log_probs,
        residual_log_probs=residual_log_probs,
        values=values,
        masked_duration_logits=masked_duration_logits,
    )
