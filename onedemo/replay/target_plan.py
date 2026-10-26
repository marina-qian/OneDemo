"""Simulator-independent phase residual state and waypoint transforms."""

import numpy as np


def quat_normalize(quat):
    quat = np.asarray(quat, dtype=np.float64)
    return quat / np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-8)


def quat_multiply(quat_a, quat_b):
    """Hamilton product for quaternions in wxyz convention."""
    quat_a = np.asarray(quat_a, dtype=np.float64)
    quat_b = np.asarray(quat_b, dtype=np.float64)
    aw, ax, ay, az = np.moveaxis(quat_a, -1, 0)
    bw, bx, by, bz = np.moveaxis(quat_b, -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def quat_conjugate(quat):
    """Return conjugates for quaternions in wxyz convention."""
    quat = np.asarray(quat, dtype=np.float64)
    result = np.array(quat, copy=True)
    result[..., 1:] *= -1.0
    return result


def quat_apply(quat, vector):
    """Rotate 3-vectors by wxyz quaternions."""
    quat = quat_normalize(quat)
    vector = np.asarray(vector, dtype=np.float64)
    w = quat[..., :1]
    xyz = quat[..., 1:]
    uv = np.cross(xyz, vector)
    uuv = np.cross(xyz, uv)
    return vector + 2.0 * (w * uv + uuv)


def rotvec_to_quat(rotvec):
    """Convert axis-angle rotation vectors to wxyz quaternions."""
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    axis = rotvec / np.maximum(angle, 1e-8)
    half_angle = 0.5 * angle
    quat = np.concatenate((np.cos(half_angle), axis * np.sin(half_angle)), axis=-1)
    identity = np.zeros_like(quat)
    identity[..., 0] = 1.0
    return np.where(angle < 1e-8, identity, quat)


def resolve_residual_scale_table(
    num_phases,
    residual_pos_scale=0.03,
    residual_rot_scale=0.26,
    residual_rot_scale_xyz=None,
    phase_residual_scales=None,
):
    """Build physical residual scales with optional per-phase overrides."""
    num_phases = int(num_phases)
    if residual_rot_scale_xyz is None:
        rot_scale = [float(residual_rot_scale)] * 3
    else:
        rot_scale = np.asarray(
            residual_rot_scale_xyz, dtype=np.float64
        ).reshape(-1)
        if rot_scale.shape != (3,) or np.any(rot_scale < 0.0):
            raise ValueError(
                "residual_rot_scale_xyz must contain three non-negative values"
            )
        rot_scale = rot_scale.tolist()
    base_scale = np.asarray(
        [float(residual_pos_scale)] * 3 + rot_scale, dtype=np.float64
    )
    if np.any(base_scale < 0.0):
        raise ValueError("residual scales must be non-negative")
    table = np.repeat(base_scale[None], num_phases, axis=0)
    seen = set()
    for override in phase_residual_scales or ():
        values = np.asarray(override, dtype=np.float64).reshape(-1)
        if values.shape != (7,):
            raise ValueError(
                "phase residual scale must contain PHASE DX DY DZ RX RY RZ"
            )
        phase_value = values[0]
        phase_index = int(phase_value)
        if phase_value != phase_index or not 0 <= phase_index < num_phases:
            raise ValueError(
                "phase residual scale index {} is invalid for {} phases".format(
                    phase_value, num_phases
                )
            )
        if phase_index in seen:
            raise ValueError(
                "phase residual scale index {} is duplicated".format(phase_index)
            )
        if np.any(values[1:] < 0.0):
            raise ValueError("phase residual scales must be non-negative")
        table[phase_index] = values[1:]
        seen.add(phase_index)
    return table


class PhaseTargetPlanBuffers(object):
    """Persistent xyz and quaternion residuals, indexed by phase."""

    def __init__(
        self,
        num_phases,
        residual_pos_scale=0.03,
        residual_rot_scale=0.26,
        residual_rot_scale_xyz=None,
        phase_residual_scales=None,
        residual_scale_table=None,
    ):
        self.num_phases = int(num_phases)
        if self.num_phases <= 0:
            raise ValueError("num_phases must be positive")
        self.xyz_offsets = np.zeros((self.num_phases, 3), dtype=np.float64)
        self.warp_quats_wxyz = np.zeros((self.num_phases, 4), dtype=np.float64)
        self.warp_quats_wxyz[:, 0] = 1.0
        if residual_scale_table is None:
            self.residual_scale_table = resolve_residual_scale_table(
                num_phases=self.num_phases,
                residual_pos_scale=residual_pos_scale,
                residual_rot_scale=residual_rot_scale,
                residual_rot_scale_xyz=residual_rot_scale_xyz,
                phase_residual_scales=phase_residual_scales,
            )
        else:
            if phase_residual_scales:
                raise ValueError(
                    "phase_residual_scales cannot be combined with residual_scale_table"
                )
            self.residual_scale_table = np.asarray(
                residual_scale_table, dtype=np.float64
            ).reshape(self.num_phases, 6)

    def reset(self):
        self.xyz_offsets.fill(0.0)
        self.warp_quats_wxyz.fill(0.0)
        self.warp_quats_wxyz[:, 0] = 1.0

    def set_physical_phase_residual(self, phase_index, xyz_offset, warp_quat_wxyz):
        """Cache an already-physical translation and wxyz rotation."""
        phase_index = int(phase_index)
        if phase_index < 0 or phase_index >= self.num_phases:
            raise IndexError("phase_index {} is out of range".format(phase_index))
        self.xyz_offsets[phase_index] = np.asarray(xyz_offset, dtype=np.float64).reshape(3)
        quat = np.asarray(warp_quat_wxyz, dtype=np.float64).reshape(4)
        self.warp_quats_wxyz[phase_index] = quat_normalize(quat)

    def physical_target_plan_residual(self, phase_indices, residual):
        """Clamp normalized 6D policy actions and apply per-phase scales.

        This mirrors ``WarpReplayEnv._physical_target_plan_residual``. The
        result is ``[dx, dy, dz, rx, ry, rz]`` in meters and radians.
        """
        if residual is None:
            return None
        phase_indices = np.asarray(phase_indices, dtype=np.int64)
        residual = np.asarray(residual, dtype=np.float64)
        scalar_phase = phase_indices.ndim == 0
        if scalar_phase:
            phase_indices = phase_indices.reshape(1)
        if residual.ndim == 1:
            residual = residual.reshape(1, -1)
        if residual.shape != (phase_indices.shape[0], 6):
            raise ValueError(
                "expected one 6D residual per phase index, got {} and {}".format(
                    phase_indices.shape, residual.shape
                )
            )
        # RoboDex clamps the selected scale-table row as well as the residual.
        phase_indices = np.clip(phase_indices, 0, self.num_phases - 1)
        physical = self.residual_scale_table[phase_indices] * np.clip(residual, -1.0, 1.0)
        return physical[0] if scalar_phase else physical

    def set_phase_target_plan(self, phase_indices, plan_actions, phase_mask=None):
        """Cache normalized 6D policy residuals for selected phases.

        ``plan_actions=None`` resets selected phases to zero translation and
        identity rotation, matching RoboDex's zero-physical-residual path.
        """
        phase_indices = np.asarray(phase_indices, dtype=np.int64)
        if phase_indices.ndim == 0:
            phase_indices = phase_indices.reshape(1)
        if np.any(phase_indices < 0) or np.any(phase_indices >= self.num_phases):
            raise IndexError("phase_indices contain an out-of-range phase")
        if len(np.unique(phase_indices)) != phase_indices.shape[0]:
            raise ValueError("phase_indices must not contain duplicate phases")
        if phase_mask is None:
            phase_mask = np.ones(phase_indices.shape[0], dtype=bool)
        else:
            phase_mask = np.asarray(phase_mask, dtype=bool).reshape(-1)
            if phase_mask.shape[0] != phase_indices.shape[0]:
                raise ValueError("phase_mask must have one entry per phase index")
        if plan_actions is None:
            physical = np.zeros((phase_indices.shape[0], 6), dtype=np.float64)
        else:
            physical = self.physical_target_plan_residual(phase_indices, plan_actions)
            if physical.ndim == 1:
                physical = physical[None]
        selected_phases = phase_indices[phase_mask]
        self.xyz_offsets[selected_phases] = physical[phase_mask, :3]
        self.warp_quats_wxyz[selected_phases] = rotvec_to_quat(physical[phase_mask, 3:6])


def compute_target_plan_warp_targets(
    demo_wrist_pos,
    demo_wrist_quat_wxyz,
    phase_indices,
    buffers,
    transform_mode="identity",
    reference_displacement=None,
    anchor_delta_pos=None,
    anchor_delta_quat_wxyz=None,
    residual_frame="world",
    residual_anchor_pos=None,
    residual_anchor_quat_wxyz=None,
):
    """Apply the RoboDex phase residual formula to source wrist targets.

    Quaternion inputs and outputs use wxyz convention. ``phase_indices`` selects
    one cached xyz/quaternion residual for each source target.
    """
    if not isinstance(buffers, PhaseTargetPlanBuffers):
        raise TypeError("buffers must be a PhaseTargetPlanBuffers instance")
    demo_wrist_pos = np.asarray(demo_wrist_pos, dtype=np.float64)
    demo_wrist_quat_wxyz = quat_normalize(demo_wrist_quat_wxyz)
    phase_indices = np.asarray(phase_indices, dtype=np.int64)
    if demo_wrist_pos.shape[-1] != 3 or demo_wrist_quat_wxyz.shape[-1] != 4:
        raise ValueError("wrist positions and quaternions must end in dimensions 3 and 4")
    if np.any(phase_indices < 0) or np.any(phase_indices >= buffers.num_phases):
        raise IndexError("phase_indices contain an out-of-range phase")

    xyz_offset = buffers.xyz_offsets[phase_indices]
    warp_quat = quat_normalize(buffers.warp_quats_wxyz[phase_indices])
    if transform_mode == "identity":
        if reference_displacement is None:
            reference_displacement = np.zeros_like(demo_wrist_pos)
        reference_displacement = np.asarray(reference_displacement, dtype=np.float64)
        base_quat = demo_wrist_quat_wxyz
        base_pos = demo_wrist_pos + reference_displacement
        learned_pos = quat_apply(warp_quat, demo_wrist_pos) + xyz_offset + reference_displacement
    elif transform_mode == "mimicgen":
        if anchor_delta_pos is None or anchor_delta_quat_wxyz is None:
            raise ValueError("mimicgen mode requires anchor delta position and quaternion")
        anchor_delta_pos = np.asarray(anchor_delta_pos, dtype=np.float64)
        anchor_delta_quat_wxyz = quat_normalize(anchor_delta_quat_wxyz)
        base_pos = quat_apply(anchor_delta_quat_wxyz, demo_wrist_pos) + anchor_delta_pos
        base_quat = quat_normalize(quat_multiply(anchor_delta_quat_wxyz, demo_wrist_quat_wxyz))
        learned_pos = quat_apply(warp_quat, base_pos) + xyz_offset
    else:
        raise ValueError("transform_mode must be 'identity' or 'mimicgen'")
    if residual_frame == "world":
        learned_quat = quat_normalize(quat_multiply(warp_quat, base_quat))
    elif residual_frame == "anchor":
        if residual_anchor_pos is None or residual_anchor_quat_wxyz is None:
            raise ValueError(
                "anchor residual frame requires an anchor position and quaternion"
            )
        residual_anchor_pos = np.asarray(residual_anchor_pos, dtype=np.float64)
        residual_anchor_quat_wxyz = quat_normalize(residual_anchor_quat_wxyz)
        anchor_quat_inverse = quat_conjugate(residual_anchor_quat_wxyz)
        base_pos_in_anchor = quat_apply(
            anchor_quat_inverse, base_pos - residual_anchor_pos
        )
        learned_pos = residual_anchor_pos + quat_apply(
            residual_anchor_quat_wxyz,
            quat_apply(warp_quat, base_pos_in_anchor) + xyz_offset,
        )
        world_warp_quat = quat_multiply(
            quat_multiply(residual_anchor_quat_wxyz, warp_quat),
            anchor_quat_inverse,
        )
        learned_quat = quat_normalize(
            quat_multiply(world_warp_quat, base_quat)
        )
    else:
        raise ValueError("residual_frame must be 'world' or 'anchor'")
    return learned_pos, learned_quat
