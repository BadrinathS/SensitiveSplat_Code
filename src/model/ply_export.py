from pathlib import Path

import matplotlib.cm as cm
import numpy as np
import torch
from einops import einsum, rearrange
from jaxtyping import Float
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation as R
from torch import Tensor


def construct_list_of_attributes(num_rest: int) -> list[str]:
    attributes = ["x", "y", "z", "nx", "ny", "nz"]
    for i in range(3):
        attributes.append(f"f_dc_{i}")
    for i in range(num_rest):
        attributes.append(f"f_rest_{i}")
    attributes.append("opacity")
    for i in range(3):
        attributes.append(f"scale_{i}")
    for i in range(4):
        attributes.append(f"rot_{i}")
    return attributes


def export_ply(
    means: Float[Tensor, "gaussian 3"],
    scales: Float[Tensor, "gaussian 3"],
    rotations: Float[Tensor, "gaussian 4"],
    harmonics: Float[Tensor, "gaussian 3 d_sh"],
    opacities: Float[Tensor, " gaussian"],
    path: Path,
    shift_and_scale: bool = False,
    save_sh_dc_only: bool = True,
):
    if shift_and_scale:
        # Shift the scene so that the median Gaussian is at the origin.
        means = means - means.median(dim=0).values

        # Rescale the scene so that most Gaussians are within range [-1, 1].
        scale_factor = means.abs().quantile(0.95, dim=0).max()
        means = means / scale_factor
        scales = scales / scale_factor

    # Apply the rotation to the Gaussian rotations.
    rotations = R.from_quat(rotations.detach().cpu().numpy()).as_matrix()
    rotations = R.from_matrix(rotations).as_quat()
    x, y, z, w = rearrange(rotations, "g xyzw -> xyzw g")
    rotations = np.stack((w, x, y, z), axis=-1)

    # Since current model use SH_degree = 4,
    # which require large memory to store, we can only save the DC band to save memory.
    f_dc = harmonics[..., 0]
    f_rest = harmonics[..., 1:].flatten(start_dim=1)

    dtype_full = [(attribute, "f4") for attribute in construct_list_of_attributes(0 if save_sh_dc_only else f_rest.shape[1])]
    elements = np.empty(means.shape[0], dtype=dtype_full)
    attributes = [
        means.detach().cpu().numpy(),
        torch.zeros_like(means).detach().cpu().numpy(),
        f_dc.detach().cpu().contiguous().numpy(),
        f_rest.detach().cpu().contiguous().numpy(),
        opacities[..., None].detach().cpu().numpy(),
        scales.log().detach().cpu().numpy(),
        rotations,
    ]
    if save_sh_dc_only:
        # remove f_rest from attributes
        attributes.pop(3)

    attributes = np.concatenate(attributes, axis=1)
    elements[:] = list(map(tuple, attributes))
    path.parent.mkdir(exist_ok=True, parents=True)
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)


def export_heatmap_ply(
    means: Float[Tensor, "gaussian 3"],
    gradnorm: Tensor,
    path: Path,
) -> None:
    """Export PLY with XYZ + RGB where color encodes sensitivity via jet colormap."""
    cmap = cm.get_cmap("jet")
    gn = gradnorm.detach().cpu().float().numpy()
    gmin, gmax = gn.min(), gn.max()
    gn_norm = (gn - gmin) / (gmax - gmin + 1e-8)
    rgb = (cmap(gn_norm)[:, :3] * 255).astype(np.uint8)

    means_np = means.detach().cpu().numpy()

    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ]
    elements = np.empty(means_np.shape[0], dtype=dtype)
    elements["x"] = means_np[:, 0]
    elements["y"] = means_np[:, 1]
    elements["z"] = means_np[:, 2]
    elements["red"]   = rgb[:, 0]
    elements["green"] = rgb[:, 1]
    elements["blue"]  = rgb[:, 2]

    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)


def export_log_heatmap_ply(
    means: Float[Tensor, "gaussian 3"],
    gradnorm: Tensor,
    path: Path,
) -> None:
    """Same as export_heatmap_ply but gradnorm is log1p-scaled before coloring.

    Spreads low-sensitivity points across more of the blue/green range so that
    high-sensitivity (red) points stand out more clearly.
    """
    cmap = cm.get_cmap("jet")
    gn = gradnorm.detach().cpu().float().numpy()
    gn_log = np.log1p(gn)
    lmin, lmax = gn_log.min(), gn_log.max()
    gn_norm = (gn_log - lmin) / (lmax - lmin + 1e-8)
    rgb = (cmap(gn_norm)[:, :3] * 255).astype(np.uint8)

    means_np = means.detach().cpu().numpy()
    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ]
    elements = np.empty(means_np.shape[0], dtype=dtype)
    elements["x"] = means_np[:, 0]
    elements["y"] = means_np[:, 1]
    elements["z"] = means_np[:, 2]
    elements["red"]   = rgb[:, 0]
    elements["green"] = rgb[:, 1]
    elements["blue"]  = rgb[:, 2]

    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)


def export_redblue_percentile_ply(
    means: Float[Tensor, "gaussian 3"],
    gradnorm: Tensor,
    top_percent: int,
    path: Path,
) -> None:
    """Red = top top_percent% sensitivity, blue = the rest. Linear scale."""
    gn = gradnorm.detach().cpu().float().numpy()
    threshold = np.percentile(gn, 100 - top_percent)
    rgb = np.where(
        (gn >= threshold)[:, None],
        np.array([[255, 0, 0]], dtype=np.uint8),   # red
        np.array([[0,   0, 255]], dtype=np.uint8),  # blue
    ).astype(np.uint8)

    means_np = means.detach().cpu().numpy()
    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ]
    elements = np.empty(means_np.shape[0], dtype=dtype)
    elements["x"] = means_np[:, 0]
    elements["y"] = means_np[:, 1]
    elements["z"] = means_np[:, 2]
    elements["red"]   = rgb[:, 0]
    elements["green"] = rgb[:, 1]
    elements["blue"]  = rgb[:, 2]

    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)


_2SHADE_COLORS = np.array([
    [0,   0,   139],   # 0–25%  → dark blue
    [173, 216, 230],   # 25–50% → light blue
    [255, 102, 102],   # 50–75% → light red
    [139, 0,   0  ],   # 75–100% → dark red
], dtype=np.uint8)


def export_2shade_ply(
    means: Float[Tensor, "gaussian 3"],
    gradnorm: Tensor,
    path: Path,
) -> None:
    """Export PLY colored in 4 bins: dark-blue / light-blue / light-red / dark-red."""
    gn = gradnorm.detach().cpu().float().numpy()
    gmin, gmax = gn.min(), gn.max()
    gn_norm = (gn - gmin) / (gmax - gmin + 1e-8)
    # Bin into 0..3 based on quartile.
    bins = np.clip((gn_norm * 4).astype(int), 0, 3)
    rgb = _2SHADE_COLORS[bins]

    means_np = means.detach().cpu().numpy()
    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ]
    elements = np.empty(means_np.shape[0], dtype=dtype)
    elements["x"] = means_np[:, 0]
    elements["y"] = means_np[:, 1]
    elements["z"] = means_np[:, 2]
    elements["red"]   = rgb[:, 0]
    elements["green"] = rgb[:, 1]
    elements["blue"]  = rgb[:, 2]

    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)


def export_pruning_mask_ply(
    means: Float[Tensor, "gaussian 3"],
    keep_mask: Tensor,
    path: Path,
) -> None:
    """Export PLY where kept Gaussians are black and pruned Gaussians are red."""
    means_np = means.detach().cpu().numpy()
    keep_np = keep_mask.detach().cpu().numpy().astype(bool)

    rgb = np.zeros((means_np.shape[0], 3), dtype=np.uint8)
    rgb[~keep_np] = [0, 255, 0]  # pruned → green (#00FF00); kept stays black

    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ]
    elements = np.empty(means_np.shape[0], dtype=dtype)
    elements["x"] = means_np[:, 0]
    elements["y"] = means_np[:, 1]
    elements["z"] = means_np[:, 2]
    elements["red"] = rgb[:, 0]
    elements["green"] = rgb[:, 1]
    elements["blue"] = rgb[:, 2]

    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)


def export_colored_ply(
    means: Float[Tensor, "gaussian 3"],
    cluster_labels: Tensor,
    num_clusters: int,
    path: Path,
) -> None:
    """Export a PLY with XYZ + RGB where color encodes cluster assignment."""
    cmap = cm.get_cmap("tab20", 20)
    colors_table = np.array([cmap(i % 20)[:3] for i in range(num_clusters)])

    labels_np = cluster_labels.detach().cpu().numpy().astype(int)
    rgb = (colors_table[labels_np] * 255).astype(np.uint8)

    means_np = means.detach().cpu().numpy()

    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ]
    elements = np.empty(means_np.shape[0], dtype=dtype)
    elements["x"] = means_np[:, 0]
    elements["y"] = means_np[:, 1]
    elements["z"] = means_np[:, 2]
    elements["red"] = rgb[:, 0]
    elements["green"] = rgb[:, 1]
    elements["blue"] = rgb[:, 2]

    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)
