"""Torch-native phase-anchor warping for batched GPU references."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from onedemo.learning.gpu_scheduler import BatchedDecisionContext


def _normalize(quaternion: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(quaternion, dim=-1)


def quaternion_inverse(quaternion: torch.Tensor) -> torch.Tensor:
    quaternion = _normalize(quaternion)
    return torch.cat((quaternion[..., :1], -quaternion[..., 1:]), dim=-1)


def quaternion_multiply(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    lw, lx, ly, lz = left.unbind(dim=-1)
    rw, rx, ry, rz = right.unbind(dim=-1)
    return torch.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        dim=-1,
    )


def quaternion_apply(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    quaternion = _normalize(quaternion)
    xyz = quaternion[..., 1:]
    uv = torch.cross(xyz, vector, dim=-1)
    uuv = torch.cross(xyz, uv, dim=-1)
    return vector + 2.0 * (quaternion[..., :1] * uv + uuv)


def rotvec_to_quaternion(rotvec: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.vector_norm(rotvec, dim=-1, keepdim=True)
    axis = rotvec / angle.clamp_min(1e-8)
    half_angle = angle * 0.5
    result = torch.cat((torch.cos(half_angle), axis * torch.sin(half_angle)), dim=-1)
    identity = torch.zeros_like(result)
    identity[..., 0] = 1.0
    return torch.where(angle < 1e-8, identity, result)


@dataclass(frozen=True)
class BatchedWarpSnapshot:
    """Read-only state returned after a phase plan update."""

    held_warps: torch.Tensor
    reference_displacements: torch.Tensor
    live_anchor_poses: torch.Tensor


class BatchedPhaseWarpState:
    """Persistent per-environment phase residual and anchor state.

    This is the GPU equivalent of ``PhaseTargetPlanBuffers`` plus
    ``RobosuiteWarpReplayEnv.phase_reference_displacement`` and
    ``phase_live_anchor_pose``. Phase IDs are global and transform IDs in the
    scheduler are used directly as indices into the state tensors.
    """

    def __init__(
        self,
        num_envs: int,
        num_arms: int,
        num_phases: int,
        *,
        residual_scale_table: torch.Tensor | None = None,
        residual_pos_scale: float = 0.03,
        residual_rot_scale: float = 0.26,
        residual_rot_scale_xyz: torch.Tensor | None = None,
        device=None,
        dtype=torch.float32,
    ):
        self.num_envs = int(num_envs)
        self.num_arms = int(num_arms)
        self.num_phases = int(num_phases)
        if self.num_envs <= 0 or self.num_arms <= 0 or self.num_phases <= 0:
            raise ValueError("warp dimensions must be positive")
        if residual_scale_table is None:
            if residual_rot_scale_xyz is None:
                rotation_scales = [float(residual_rot_scale)] * 3
            else:
                rotation_scales = torch.as_tensor(
                    residual_rot_scale_xyz, dtype=dtype, device=device
                ).reshape(-1)
                if rotation_scales.shape != (3,) or torch.any(rotation_scales < 0):
                    raise ValueError("residual_rot_scale_xyz must have shape [3]")
            scale = torch.tensor(
                [float(residual_pos_scale)] * 3 + [float(x) for x in rotation_scales],
                dtype=dtype,
                device=device,
            )
            if torch.any(scale < 0):
                raise ValueError("residual scales must be non-negative")
            residual_scale_table = scale.expand(self.num_phases, -1).clone()
        else:
            residual_scale_table = torch.as_tensor(
                residual_scale_table, dtype=dtype, device=device
            )
            if residual_scale_table.shape != (self.num_phases, 6):
                raise ValueError("residual_scale_table must have shape [P, 6]")
            if torch.any(residual_scale_table < 0):
                raise ValueError("residual scales must be non-negative")
        self.device = residual_scale_table.device
        self.dtype = residual_scale_table.dtype
        self.residual_scale_table = residual_scale_table.clone()
        self.xyz_offsets = torch.zeros(
            (self.num_envs, self.num_phases, 3),
            dtype=self.dtype,
            device=self.device,
        )
        self.warp_quaternions = torch.zeros(
            (self.num_envs, self.num_phases, 4),
            dtype=self.dtype,
            device=self.device,
        )
        self.warp_quaternions[..., 0] = 1.0
        self.reference_displacements = torch.zeros_like(self.xyz_offsets)
        self.live_anchor_poses = torch.zeros(
            (self.num_envs, self.num_phases, 7),
            dtype=self.dtype,
            device=self.device,
        )
        self.live_anchor_poses[..., 3] = 1.0
        self.current_transform_ids = torch.full(
            (self.num_envs, self.num_arms),
            -1,
            dtype=torch.long,
            device=self.device,
        )

    def reset(self) -> None:
        self.xyz_offsets.zero_()
        self.warp_quaternions.zero_()
        self.warp_quaternions[..., 0] = 1.0
        self.reference_displacements.zero_()
        self.live_anchor_poses.zero_()
        self.live_anchor_poses[..., 3] = 1.0
        self.current_transform_ids.fill_(-1)

    def set_phase_target_plan(
        self,
        context: BatchedDecisionContext,
        normalized_residuals: torch.Tensor | None,
        live_phase_anchor_poses: torch.Tensor,
        reference_phase_anchor_poses: torch.Tensor,
    ) -> BatchedWarpSnapshot:
        """Cache residuals and anchor displacement for active decisions."""

        if context.mask.shape != (self.num_envs, self.num_arms):
            raise ValueError("context dimensions do not match warp state")
        expected = (self.num_envs, self.num_phases, 7)
        if live_phase_anchor_poses.shape != expected:
            raise ValueError("live_phase_anchor_poses must have shape [N, P, 7]")
        if reference_phase_anchor_poses.shape != expected:
            raise ValueError("reference_phase_anchor_poses must have shape [N, P, 7]")
        if normalized_residuals is None:
            normalized_residuals = torch.zeros(
                (self.num_envs, self.num_arms, 6),
                dtype=self.dtype,
                device=self.device,
            )
        if normalized_residuals.shape != (self.num_envs, self.num_arms, 6):
            raise ValueError("normalized_residuals must have shape [N, A, 6]")
        tensors = (context.mask, context.transform_ids, normalized_residuals,
                   live_phase_anchor_poses, reference_phase_anchor_poses)
        if any(tensor.device != self.device for tensor in tensors):
            raise ValueError("warp inputs must be on one device")
        normalized_residuals = normalized_residuals.to(dtype=self.dtype)
        live_phase_anchor_poses = live_phase_anchor_poses.to(dtype=self.dtype)
        reference_phase_anchor_poses = reference_phase_anchor_poses.to(
            dtype=self.dtype
        )
        if torch.any(context.mask & (context.transform_ids < 0)):
            raise ValueError("active decisions require valid transform IDs")

        active = context.mask
        env_ids, arm_ids = torch.where(active)
        phase_ids = context.transform_ids[active]
        live = live_phase_anchor_poses[env_ids, phase_ids]
        source = reference_phase_anchor_poses[env_ids, phase_ids]
        self.reference_displacements[env_ids, phase_ids] = (
            live[:, :3] - source[:, :3]
        )
        self.live_anchor_poses[env_ids, phase_ids] = live
        physical = self.residual_scale_table[phase_ids] * normalized_residuals[
            active
        ].clamp(-1.0, 1.0)
        self.xyz_offsets[env_ids, phase_ids] = physical[:, :3]
        self.warp_quaternions[env_ids, phase_ids] = rotvec_to_quaternion(
            physical[:, 3:]
        )
        self.current_transform_ids[env_ids, arm_ids] = phase_ids
        return self.snapshot()

    def snapshot(self) -> BatchedWarpSnapshot:
        safe_ids = self.current_transform_ids.clamp_min(0)
        env_ids = torch.arange(self.num_envs, device=self.device)[:, None]
        held = torch.cat(
            (
                self.xyz_offsets[env_ids, safe_ids],
                self.warp_quaternions[env_ids, safe_ids],
            ),
            dim=-1,
        )
        held = torch.where(
            (self.current_transform_ids >= 0)[..., None],
            held,
            torch.cat(
                (
                    torch.zeros_like(held[..., :3]),
                    torch.ones_like(held[..., 3:4]),
                    torch.zeros_like(held[..., 4:]),
                ),
                dim=-1,
            ),
        )
        return BatchedWarpSnapshot(
            held_warps=held,
            reference_displacements=self.reference_displacements.clone(),
            live_anchor_poses=self.live_anchor_poses.clone(),
        )

    def warped_targets(
        self,
        source_pose: torch.Tensor,
        phase_ids: torch.Tensor,
        *,
        residual_frame: str = "world",
    ) -> torch.Tensor:
        """Warp source target poses using one phase per environment/arm."""

        if source_pose.shape != (self.num_envs, self.num_arms, 7):
            raise ValueError("source_pose must have shape [N, A, 7]")
        if phase_ids.shape != (self.num_envs, self.num_arms):
            raise ValueError("phase_ids must have shape [N, A]")
        if residual_frame not in ("world", "anchor"):
            raise ValueError("residual_frame must be 'world' or 'anchor'")
        if source_pose.device != self.device or phase_ids.device != self.device:
            raise ValueError("warp inputs must be on one device")
        if torch.any(phase_ids < 0) or torch.any(phase_ids >= self.num_phases):
            raise ValueError("phase_ids contain an out-of-range phase")

        env_ids = torch.arange(self.num_envs, device=self.device)[:, None]
        displacement = self.reference_displacements[env_ids, phase_ids]
        xyz_offset = self.xyz_offsets[env_ids, phase_ids]
        warp_quaternion = self.warp_quaternions[env_ids, phase_ids]
        live_anchor = self.live_anchor_poses[env_ids, phase_ids]
        source_position = source_pose[..., :3]
        source_quaternion = _normalize(source_pose[..., 3:])
        base_position = source_position + displacement
        if residual_frame == "world":
            learned_position = (
                quaternion_apply(warp_quaternion, source_position)
                + xyz_offset
                + displacement
            )
            learned_quaternion = _normalize(
                quaternion_multiply(warp_quaternion, source_quaternion)
            )
        else:
            anchor_position = live_anchor[..., :3]
            anchor_quaternion = _normalize(live_anchor[..., 3:])
            anchor_inverse = quaternion_inverse(anchor_quaternion)
            base_in_anchor = quaternion_apply(
                anchor_inverse, base_position - anchor_position
            )
            learned_position = anchor_position + quaternion_apply(
                anchor_quaternion,
                quaternion_apply(warp_quaternion, base_in_anchor) + xyz_offset,
            )
            world_warp = quaternion_multiply(
                quaternion_multiply(anchor_quaternion, warp_quaternion),
                anchor_inverse,
            )
            learned_quaternion = _normalize(
                quaternion_multiply(world_warp, source_quaternion)
            )
        return torch.cat((learned_position, learned_quaternion), dim=-1)
