"""Measured-state representations, shared by statistics and rollout."""

import torch

from .control_encoding import LIBERO_FLU, axis_angle_matrix


def encode_state(value, encoding):
    if encoding == "native":
        return value
    if encoding == "libero_flu_bi":
        if value.shape[-1] != 15:
            raise ValueError("LIBERO state is joint7, EEF xyz/axis-angle6 and fingers2")
        work = value if value.dtype == torch.float64 else value.float()
        basis = work.new_tensor(LIBERO_FLU)
        rotation = basis @ axis_angle_matrix(work[..., 10:13])
        rot6d = rotation[..., :, :2].transpose(-1, -2).flatten(-2)
        aperture = 0.5 * (work[..., 13:14] - work[..., 14:15])
        return torch.cat((work[..., :7], work[..., 7:10] @ basis.T, rot6d, aperture), -1).to(
            value.dtype
        )
    if encoding != "libero_rot6d" or value.shape[-1] != 8:
        raise ValueError("LIBERO state is xyz, axis-angle orientation, two gripper joints")
    # The matrix exponential handles zero and near-pi rotations without branches.
    work = value if value.dtype == torch.float64 else value.float()
    x, y, z = work[..., 3:6].unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1)
    rotation = torch.linalg.matrix_exp(skew.reshape(*x.shape, 3, 3))
    rot6d = rotation[..., :, :2].transpose(-1, -2).flatten(-2)
    return torch.cat((work[..., :3], rot6d, work[..., 6:]), -1).to(value.dtype)
