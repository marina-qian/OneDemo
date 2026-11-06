# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Licensed under the NVIDIA Source Code License; see NVIDIA_LICENSE.
# Adapted from demo_aug/mimicgen for the OneDemo backend.

import numpy as np

def make_pose(pos, rot):
    """
    Make homogenous pose matrices from a set of translation vectors and rotation matrices.

    Args:
        pos (np.array): batch of position vectors with last dimension of 3
        rot (np.array): batch of rotation matrices with last 2 dimensions of (3, 3)

    Returns:
        pose (np.array): batch of pose matrices with last 2 dimensions of (4, 4)
    """
    assert pos.shape[:-1] == rot.shape[:-2]
    assert pos.shape[-1] == rot.shape[-2] == rot.shape[-1] == 3
    pose = np.zeros(pos.shape[:-1] + (4, 4))
    pose[..., :3, :3] = rot
    pose[..., :3, 3] = pos
    pose[..., 3, 3] = 1.
    return pose

def unmake_pose(pose):
    """
    Split homogenous pose matrices back into translation vectors and rotation matrices.

    Args:
        pose (np.array): batch of pose matrices with last 2 dimensions of (4, 4)

    Returns:
        pos (np.array): batch of position vectors with last dimension of 3
        rot (np.array): batch of rotation matrices with last 2 dimensions of (3, 3)
    """
    return pose[..., :3, 3], pose[..., :3, :3]
