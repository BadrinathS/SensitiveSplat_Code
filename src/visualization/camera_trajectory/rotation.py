import numpy as np
import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor


@torch.no_grad()
def generate_rotation_trajectory(
    extrinsics: Float[Tensor, "*#batch 4 4"],
    t: Float[Tensor, " time_step"],
    amplitude_deg: float,
    axis: str,
    num_cycles: int = 2,
) -> Float[Tensor, "*batch time_step 4 4"]:
    """Sinusoidal oscillation trajectory around a camera-local axis.

    axis: 'yaw' (Y), 'pitch' (X), or 'roll' (Z)
    Applies E @ R_local(t) so rotation is in camera space.
    """
    amplitude = np.deg2rad(amplitude_deg)
    angles = amplitude * torch.sin(2 * torch.pi * num_cycles * t)  # [T]
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    T = t.shape[0]

    tf = torch.eye(4, dtype=t.dtype, device=t.device).unsqueeze(0).expand(T, -1, -1).clone()

    if axis == "yaw":
        tf[:, 0, 0] = cos_a
        tf[:, 0, 2] = sin_a
        tf[:, 2, 0] = -sin_a
        tf[:, 2, 2] = cos_a
    elif axis == "pitch":
        tf[:, 1, 1] = cos_a
        tf[:, 1, 2] = -sin_a
        tf[:, 2, 1] = sin_a
        tf[:, 2, 2] = cos_a
    elif axis == "roll":
        tf[:, 0, 0] = cos_a
        tf[:, 0, 1] = -sin_a
        tf[:, 1, 0] = sin_a
        tf[:, 1, 1] = cos_a
    else:
        raise ValueError(f"axis must be 'yaw', 'pitch', or 'roll', got '{axis}'")

    # [*batch, 1, 4, 4] @ [T, 4, 4] -> [*batch, T, 4, 4]
    return rearrange(extrinsics, "... i j -> ... () i j") @ tf
