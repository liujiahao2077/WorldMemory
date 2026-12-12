"""Physical LIBERO controls in the Phoenix right-arm coordinate convention."""

import torch

LIBERO_FLU = ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
LIBERO_CONTROL_SCALE = (0.05, 0.05, 0.05, 0.5, 0.5, 0.5)
LIBERO_FRAME_CONTRACT = {
    "version": "libero_osc_flu_b_identity_v1",
    "world_from_source": LIBERO_FLU,
    "source_ee_from_canonical_ee": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "controller_scale": LIBERO_CONTROL_SCALE,
    "state": "A_p__A_R_B__column_first_rot6d",
    "action": "world_delta_xyz_m__canonical_local_rotvec_rad__gripper_open01",
    "temporal_pairing": "action_t_with_state_t_no_shift",
}


def axis_angle_matrix(value):
    work = value if value.dtype == torch.float64 else value.float()
    x, y, z = work.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1)
    return torch.linalg.matrix_exp(skew.reshape(*x.shape, 3, 3))


def _paired_state(value, state):
    if value.shape[-1] != 7 or state is None or state.shape[-1] != 15:
        raise ValueError("LIBERO controls require action7 and joint7/EEF6/fingers2 state")
    if state.ndim == value.ndim - 1:
        state = state.unsqueeze(-2)
    if torch.broadcast_shapes(value.shape[:-1], state.shape[:-1]) != value.shape[:-1]:
        raise ValueError("LIBERO controls and their measured states must align")
    return state.to(device=value.device, dtype=value.dtype)


def encode_controls(value, state, encoding):
    """Pair each submitted native OSC command with its measured source state."""
    if encoding == "native":
        return value
    if encoding != "libero_flu_bi":
        raise ValueError("Unknown control encoding")
    state = _paired_state(value, state)
    work = value if value.dtype == torch.float64 else value.float()
    rotation = axis_angle_matrix(state[..., 10:13])
    basis = work.new_tensor(LIBERO_FLU)
    scaled = work[..., :6].clamp(-1, 1) * work.new_tensor(LIBERO_CONTROL_SCALE)
    local = (rotation.transpose(-1, -2) @ scaled[..., 3:, None]).squeeze(-1)
    opened = (1 - work[..., 6:7].clamp(-1, 1)) * 0.5
    return torch.cat((scaled[..., :3] @ basis.T, local, opened), -1).to(value.dtype)


def decode_controls(value, state, encoding):
    """Convert one prediction using the state measured immediately before execution."""
    if encoding == "native":
        return value
    if encoding != "libero_flu_bi":
        raise ValueError("Unknown control encoding")
    state = _paired_state(value, state)
    work = value if value.dtype == torch.float64 else value.float()
    rotation = axis_angle_matrix(state[..., 10:13])
    basis = work.new_tensor(LIBERO_FLU)
    world = (rotation @ work[..., 3:6, None]).squeeze(-1)
    physical = torch.cat((work[..., :3] @ basis, world), -1)
    command = physical / work.new_tensor(LIBERO_CONTROL_SCALE)
    gripper = 1 - 2 * work[..., 6:7].clamp(0, 1)
    return torch.cat((command, gripper), -1).to(value.dtype)
