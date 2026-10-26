"""Torch-native concurrent multi-arm phase scheduling for GPU rollouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class BatchedDecisionContext:
    """Dense decision metadata; ``mask`` identifies active env-arm rows."""

    mask: torch.Tensor
    demo_ids: torch.Tensor
    phase_counters: torch.Tensor
    transform_ids: torch.Tensor
    valid_duration_bins: torch.Tensor
    reference_cursors: torch.Tensor
    selected_horizons: torch.Tensor

    @property
    def num_decisions(self) -> int:
        return int(self.mask.sum())

    @property
    def active_env_ids(self) -> torch.Tensor:
        return torch.where(self.mask)[0]

    @property
    def active_arm_ids(self) -> torch.Tensor:
        return torch.where(self.mask)[1]


class BatchedBimanualScheduler:
    """Shared-clock scheduler with independent arm phase boundaries.

    This is the vectorized equivalent of the phase scheduling in
    ``collect_option_rollout``. Each environment has one reference cursor and
    selected horizon, while every arm maintains its own local phase counter and
    phase-end cursor. Final phases absorb the remainder of that environment's
    selected reference horizon.
    """

    def __init__(
        self,
        phase_sequences: Sequence[Sequence[int]],
        commit_steps: int,
        num_duration_bins: int,
    ):
        self.phase_sequences = tuple(
            tuple(int(phase_id) for phase_id in sequence)
            for sequence in phase_sequences
        )
        if len(self.phase_sequences) != 2:
            raise ValueError("bimanual scheduler requires exactly two arm sequences")
        if any(not sequence for sequence in self.phase_sequences):
            raise ValueError("every arm must contain at least one phase")
        flat_phase_ids = [
            phase_id
            for sequence in self.phase_sequences
            for phase_id in sequence
        ]
        if sorted(flat_phase_ids) != list(range(len(flat_phase_ids))):
            raise ValueError("phase IDs must be globally unique and contiguous")
        self.commit_steps = int(commit_steps)
        self.num_duration_bins = int(num_duration_bins)
        if self.commit_steps <= 0 or self.num_duration_bins <= 0:
            raise ValueError("commit_steps and num_duration_bins must be positive")

        self._phase_table_cpu = torch.full(
            (2, max(len(sequence) for sequence in self.phase_sequences)),
            -1,
            dtype=torch.long,
        )
        for arm_index, sequence in enumerate(self.phase_sequences):
            self._phase_table_cpu[arm_index, : len(sequence)] = torch.tensor(
                sequence, dtype=torch.long
            )
        self._phase_counts_cpu = torch.tensor(
            [len(sequence) for sequence in self.phase_sequences], dtype=torch.long
        )
        self._is_reset = False

    @property
    def num_arms(self) -> int:
        return 2

    @property
    def num_envs(self) -> int:
        self._require_reset()
        return len(self.demo_ids)

    @property
    def done_mask(self) -> torch.Tensor:
        self._require_reset()
        return self.reference_cursors >= self.selected_horizons

    @property
    def all_done(self) -> bool:
        return bool(torch.all(self.done_mask))

    @property
    def reference_indices(self) -> torch.Tensor:
        """Per-environment padded-reference row indices for the next step."""

        self._require_reset()
        return torch.minimum(
            self.reference_cursors,
            self.selected_horizons - 1,
        )

    def reset(
        self,
        selected_horizons: torch.Tensor,
        demo_ids: torch.Tensor,
    ) -> BatchedDecisionContext:
        selected_horizons = torch.as_tensor(selected_horizons, dtype=torch.long)
        demo_ids = torch.as_tensor(
            demo_ids, dtype=torch.long, device=selected_horizons.device
        )
        if selected_horizons.ndim != 1 or selected_horizons.numel() == 0:
            raise ValueError("selected_horizons must have shape [N]")
        if demo_ids.shape != selected_horizons.shape:
            raise ValueError("demo_ids must have the same [N] shape as horizons")
        if torch.any(selected_horizons <= 0):
            raise ValueError("selected horizons must be positive")

        self.device = selected_horizons.device
        self.selected_horizons = selected_horizons.clone()
        self.demo_ids = demo_ids.clone()
        self.reference_cursors = torch.zeros_like(selected_horizons)
        self.phase_counters = torch.full(
            (len(selected_horizons), self.num_arms),
            -1,
            dtype=torch.long,
            device=self.device,
        )
        self.phase_ends = torch.zeros_like(self.phase_counters)
        self.phase_table = self._phase_table_cpu.to(self.device)
        self.phase_counts = self._phase_counts_cpu.to(self.device)
        self._is_reset = True
        context = self.decision_context()
        self._validate_available_steps(context)
        return context

    def decision_context(self) -> BatchedDecisionContext:
        self._require_reset()
        next_phases = self.phase_counters + 1
        phase_counts = self.phase_counts[None]
        mask = (
            (~self.done_mask[:, None])
            & (self.phase_ends == self.reference_cursors[:, None])
            & (next_phases < phase_counts)
        )
        safe_next_phases = torch.minimum(
            next_phases.clamp(min=0), phase_counts - 1
        )
        transform_ids = self.phase_table[
            torch.arange(self.num_arms, device=self.device)[None],
            safe_next_phases,
        ]
        transform_ids = torch.where(mask, transform_ids, -1)

        remaining_phases = phase_counts - safe_next_phases - 1
        reserved_steps = (
            torch.clamp(remaining_phases - 1, min=0) * self.commit_steps
            + (remaining_phases > 0).long()
        )
        remaining_steps = (
            self.selected_horizons[:, None] - self.reference_cursors[:, None]
        )
        available_steps = remaining_steps - reserved_steps
        valid_duration_bins = torch.clamp(
            torch.div(available_steps, self.commit_steps, rounding_mode="floor"),
            min=1,
            max=self.num_duration_bins,
        )
        valid_duration_bins = torch.where(mask, valid_duration_bins, 0)
        return BatchedDecisionContext(
            mask=mask,
            demo_ids=self.demo_ids[:, None].expand(-1, self.num_arms),
            phase_counters=torch.where(mask, safe_next_phases, -1),
            transform_ids=transform_ids,
            valid_duration_bins=valid_duration_bins,
            reference_cursors=self.reference_cursors.clone(),
            selected_horizons=self.selected_horizons.clone(),
        )

    def commit(self, duration_bins: torch.Tensor) -> BatchedDecisionContext:
        """Commit duration choices for every active env-arm decision."""

        context = self.decision_context()
        self._validate_available_steps(context)
        duration_bins = torch.as_tensor(
            duration_bins, dtype=torch.long, device=self.device
        )
        if duration_bins.shape != context.mask.shape:
            raise ValueError("duration_bins must have shape [N, 2]")
        invalid = context.mask & (
            (duration_bins < 0)
            | (duration_bins >= context.valid_duration_bins)
        )
        if torch.any(invalid):
            raise ValueError("duration bin is outside its valid per-arm range")

        self.phase_counters = torch.where(
            context.mask, context.phase_counters, self.phase_counters
        )
        is_final = context.phase_counters == (self.phase_counts[None] - 1)
        duration_ends = (
            self.reference_cursors[:, None]
            + (duration_bins + 1) * self.commit_steps
        )
        proposed_ends = torch.where(
            is_final,
            self.selected_horizons[:, None],
            duration_ends,
        )
        self.phase_ends = torch.where(
            context.mask, proposed_ends, self.phase_ends
        )
        return context

    def advance(self) -> None:
        """Advance the shared reference clock by one simulator step."""

        self._require_reset()
        if torch.any(self.decision_context().mask):
            raise RuntimeError(
                "all active arm decisions must be committed before advance"
            )
        self.reference_cursors = torch.minimum(
            self.reference_cursors + (~self.done_mask).long(),
            self.selected_horizons,
        )

    def _validate_available_steps(self, context: BatchedDecisionContext) -> None:
        if not torch.any(context.mask):
            return
        remaining_phases = (
            self.phase_counts[None] - context.phase_counters.clamp(min=0) - 1
        )
        reserved_steps = (
            torch.clamp(remaining_phases - 1, min=0) * self.commit_steps
            + (remaining_phases > 0).long()
        )
        available_steps = (
            context.selected_horizons[:, None]
            - context.reference_cursors[:, None]
            - reserved_steps
        )
        minimum_steps = torch.where(
            remaining_phases == 0,
            torch.ones_like(remaining_phases),
            torch.full_like(remaining_phases, self.commit_steps),
        )
        if torch.any(context.mask & (available_steps < minimum_steps)):
            raise RuntimeError(
                "selected reference is too short for its arm phase program"
            )

    def _require_reset(self) -> None:
        if not self._is_reset:
            raise RuntimeError("scheduler.reset must be called first")
