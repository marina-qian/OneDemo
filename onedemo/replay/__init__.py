"""Contracts shared by simulator-specific replay backends."""

from onedemo.replay.protocol import (
    ReferenceProgram,
    ReferenceProgramInfo,
    ReplayEnvironment,
    ReplayStep,
    validate_reference_program,
    validate_replay_environment,
)
from onedemo.replay.target_plan import (
    PhaseTargetPlanBuffers,
    compute_target_plan_warp_targets,
    quat_apply,
    quat_conjugate,
    quat_multiply,
    quat_normalize,
    resolve_residual_scale_table,
    rotvec_to_quat,
)

__all__ = [
    "ReferenceProgram",
    "ReferenceProgramInfo",
    "ReplayEnvironment",
    "ReplayStep",
    "validate_reference_program",
    "validate_replay_environment",
    "PhaseTargetPlanBuffers",
    "compute_target_plan_warp_targets",
    "quat_apply",
    "quat_conjugate",
    "quat_multiply",
    "quat_normalize",
    "resolve_residual_scale_table",
    "rotvec_to_quat",
]
