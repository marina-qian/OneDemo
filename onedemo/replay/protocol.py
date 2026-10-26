"""Structural contracts for reference programs and replay environments.

Backends may use different simulators, controllers, and dataset formats. They
meet the training pipeline at two small interfaces: an immutable description of
the per-arm phase program and a shared-clock replay environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np


ReplayStep = Tuple[np.ndarray, float, bool, Mapping[str, Any]]


@runtime_checkable
class ReferenceProgram(Protocol):
    """Reference metadata consumed by the option rollout collector."""

    @property
    def arm_names(self) -> Sequence[str]:
        """Stable arm ordering used by poses, actions, and phase sequences."""

    @property
    def phase_sequences(self) -> Sequence[Sequence[int]]:
        """One ordered sequence of globally unique phase IDs per arm."""

    @property
    def trajectory_length(self) -> int:
        """Number of shared-clock controller targets in the reference."""


@runtime_checkable
class ReplayEnvironment(Protocol):
    """Backend contract required by simulator-independent option training.

    All arms advance together when :meth:`step` consumes one reference target.
    Phase boundaries remain arm-specific through :meth:`set_phase_target_plan`.
    """

    @property
    def reference(self) -> ReferenceProgram:
        """Reference trajectory and per-arm phase program."""

    @property
    def trajectory_length(self) -> int:
        """Shared replay horizon, equal to ``reference.trajectory_length``."""

    @property
    def observation_dim(self) -> int:
        """Width of the flat policy observation returned by this backend."""

    @property
    def reference_done(self) -> bool:
        """Whether all shared-clock reference targets have been consumed."""

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Reset one episode and return its initial policy observation."""

    def policy_observation(
        self, active_arm_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Return the current flat observation, optionally marking deciding arms."""

    def set_phase_target_plan(
        self,
        phase_index: int,
        plan_action: Optional[np.ndarray] = None,
        arm_index: int = 0,
        reference_end_index: Optional[int] = None,
    ) -> None:
        """Activate one arm's next phase and hold its plan until its next boundary."""

    def step(self) -> ReplayStep:
        """Execute one synchronized target for every arm."""

    def terminal_success(self) -> bool:
        """Return the task success state at the end of the replay horizon."""

    def close(self) -> None:
        """Release simulator and rendering resources."""


@dataclass(frozen=True)
class ReferenceProgramInfo:
    """Normalized, validated reference-program metadata."""

    arm_names: Tuple[str, ...]
    phase_sequences: Tuple[Tuple[int, ...], ...]
    trajectory_length: int

    @property
    def num_arms(self) -> int:
        return len(self.arm_names)

    @property
    def num_transforms(self) -> int:
        return sum(len(sequence) for sequence in self.phase_sequences)


def validate_reference_program(reference: ReferenceProgram) -> ReferenceProgramInfo:
    """Validate the invariants shared by all simulator backends."""

    if not isinstance(reference, ReferenceProgram):
        raise TypeError("reference does not implement ReferenceProgram")

    arm_names = tuple(str(name).strip() for name in reference.arm_names)
    if not arm_names or any(not name for name in arm_names):
        raise ValueError("arm_names must contain at least one non-empty name")
    if len(set(arm_names)) != len(arm_names):
        raise ValueError("arm_names must be unique")

    raw_sequences = tuple(reference.phase_sequences)
    if len(raw_sequences) != len(arm_names):
        raise ValueError(
            "phase_sequences must contain exactly one sequence per arm"
        )

    phase_sequences = []
    for arm_name, raw_sequence in zip(arm_names, raw_sequences):
        sequence = tuple(raw_sequence)
        if not sequence:
            raise ValueError(f"arm {arm_name!r} must contain at least one phase")
        if any(
            isinstance(phase_id, bool)
            or not isinstance(phase_id, (int, np.integer))
            for phase_id in sequence
        ):
            raise TypeError(f"arm {arm_name!r} phase IDs must be integers")
        phase_sequences.append(tuple(int(phase_id) for phase_id in sequence))

    flat_phase_ids = [
        phase_id for sequence in phase_sequences for phase_id in sequence
    ]
    expected_phase_ids = list(range(len(flat_phase_ids)))
    if sorted(flat_phase_ids) != expected_phase_ids:
        raise ValueError(
            "phase IDs must be globally unique and contiguous from zero; "
            f"got {flat_phase_ids}"
        )

    trajectory_length = int(reference.trajectory_length)
    if trajectory_length <= 0:
        raise ValueError("trajectory_length must be positive")

    return ReferenceProgramInfo(
        arm_names=arm_names,
        phase_sequences=tuple(phase_sequences),
        trajectory_length=trajectory_length,
    )


def validate_replay_environment(replay: ReplayEnvironment) -> ReferenceProgramInfo:
    """Validate a replay backend without resetting or stepping its simulator."""

    if not isinstance(replay, ReplayEnvironment):
        raise TypeError("replay does not implement ReplayEnvironment")

    reference_info = validate_reference_program(replay.reference)
    if int(replay.trajectory_length) != reference_info.trajectory_length:
        raise ValueError(
            "replay trajectory_length must match reference.trajectory_length"
        )
    if int(replay.observation_dim) <= 0:
        raise ValueError("observation_dim must be positive")
    return reference_info
