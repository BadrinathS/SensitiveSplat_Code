"""
2D pointmap visualization utilities for Gaussian sensitivity analysis.

All functions project 3D Gaussian means to 2D image coordinates and render
them as scatter plots with various coloring schemes.
"""

import os

import matplotlib.cm as cm
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter


def _to_image_coords(means_np, E, K, img_size):
    """Project [N,3] world points through extrinsics E and intrinsics K to pixel coords.

    Returns (u, v, front_mask) for all points (including out-of-image ones).
    """
    ones = np.ones((means_np.shape[0], 1))
    cam = (E @ np.concatenate([means_np, ones], axis=1).T).T[:, :3]
    fx, fy = K[0, 0] * img_size, K[1, 1] * img_size
    cx, cy = K[0, 2] * img_size, K[1, 2] * img_size
    front = cam[:, 2] > 0
    u = np.where(front, (cam[:, 0] * fx / np.where(front, cam[:, 2], 1)) + cx, -1)
    v = np.where(front, (cam[:, 1] * fy / np.where(front, cam[:, 2], 1)) + cy, -1)
    z = cam[:, 2]
    return u, v, z, front


def project_gaussians_to_2d(means, intrinsics, extrinsics, img_size):
    """Returns (u, v, orig_indices) for in-bounds projected Gaussians."""
    means_np = means.detach().cpu().float().numpy()
    E = extrinsics.detach().cpu().float().numpy()
    K = intrinsics.detach().cpu().float().numpy()
    u, v, _, front = _to_image_coords(means_np, E, K, img_size)
    in_bounds = front & (u >= 0) & (u < img_size) & (v >= 0) & (v < img_size)
    idx = np.where(in_bounds)[0]
    return u[idx], v[idx], idx


def _make_scatter_fig(img_size):
    fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, img_size)
    ax.set_ylim(img_size, 0)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return fig, ax


def _save_close(fig, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0, facecolor="white")
    plt.close(fig)


def get_cluster_colors(num_clusters):
    cmap = cm.get_cmap("tab20", 20)
    return np.array([cmap(i % 20)[:3] for i in range(num_clusters)])


def save_sensitivity_pointmap(
    means,
    gradnorm,
    intrinsics,
    extrinsics,
    save_path,
    img_size=256,
    rgb_image=None,
    color_override=None,
):
    """Render sensitivity heatmap (coolwarm) or solid color onto projected Gaussians."""
    u, v, idx = project_gaussians_to_2d(means, intrinsics, extrinsics, img_size)
    if len(idx) == 0:
        plt.close("all")
        return
    scores_np = gradnorm.detach().cpu().float().numpy()[idx]

    if color_override is not None:
        colors = color_override
    else:
        s_lo, s_hi = np.percentile(scores_np, 2), np.percentile(scores_np, 98)
        scores_vis = np.clip((scores_np - s_lo) / (s_hi - s_lo + 1e-8), 0, 1)
        colors = cm.get_cmap("coolwarm")(scores_vis)[:, :3]

    fig, ax = _make_scatter_fig(img_size)
    ax.scatter(u, v, c=colors, s=1, marker="o", alpha=1.0, linewidths=0)
    _save_close(fig, save_path)


def save_segmentation_pointmap(
    means, cluster_labels, cluster_colors_arr, intrinsics, extrinsics, save_path, img_size=256
):
    """Color each projected Gaussian by its cluster ID."""
    u, v, idx = project_gaussians_to_2d(means, intrinsics, extrinsics, img_size)
    if len(idx) == 0:
        return
    labels_np = cluster_labels.detach().cpu().long().numpy()
    point_colors = cluster_colors_arr[labels_np[idx]]

    fig, ax = _make_scatter_fig(img_size)
    ax.scatter(u, v, c=point_colors, s=1, marker="o", alpha=1.0, linewidths=0)
    _save_close(fig, save_path)


def save_importance_barchart(cluster_means_tensor, cluster_colors_arr, save_path):
    """Bar chart of per-cluster average RSS, sorted by importance."""
    vals = cluster_means_tensor.detach().cpu().float().numpy()
    order = np.argsort(vals)[::-1]
    fig, ax = plt.subplots(figsize=(8, 3), dpi=100)
    ax.bar(np.arange(len(vals)), vals[order], color=cluster_colors_arr[order], width=0.8)
    ax.set_title("Region Importance (Avg. RSS)", fontsize=12)
    ax.set_xlabel("Region (sorted by importance)")
    ax.set_ylabel("Avg. RSS")
    ax.set_xticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0.1, facecolor="white")
    plt.close(fig)


def save_quota_strips(cluster_means_tensor, cluster_colors_arr, save_path):
    """Proportional color strips showing per-cluster pruning quota allocation."""
    vals = cluster_means_tensor.detach().cpu().float().numpy()
    total = vals.sum()
    quotas = vals / (total + 1e-8)
    order = np.argsort(vals)[::-1]

    fig, ax = plt.subplots(figsize=(6, 0.6), dpi=100)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    x = 0.0
    for k in order:
        w = float(quotas[k])
        ax.add_patch(patches.Rectangle((x, 0), w, 1, color=cluster_colors_arr[k]))
        x += w
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0, facecolor="white")
    plt.close(fig)


def save_binary_mask_pointmap(
    means, keep_mask_bool, intrinsics, extrinsics, save_path, img_size=256
):
    """Green = kept Gaussians, gray = pruned Gaussians."""
    u, v, idx = project_gaussians_to_2d(means, intrinsics, extrinsics, img_size)
    if len(idx) == 0:
        return
    kept = keep_mask_bool.detach().cpu().numpy()[idx]
    colors = np.where(
        kept[:, None], np.array([[0.18, 0.65, 0.18]]), np.array([[0.75, 0.75, 0.75]])
    )

    fig, ax = _make_scatter_fig(img_size)
    if (~kept).any():
        ax.scatter(u[~kept], v[~kept], c=colors[~kept], s=1, marker="o", alpha=1.0, linewidths=0)
    if kept.any():
        ax.scatter(u[kept], v[kept], c=colors[kept], s=1, marker="o", alpha=1.0, linewidths=0)
    _save_close(fig, save_path)


def save_bw_pointmap(
    means, intrinsics, extrinsics, save_path, img_size=256, dot_size=2, subsample_ratio=1.0
):
    """Black dots on white background. subsample_ratio < 1.0 randomly thins points."""
    u, v, _ = project_gaussians_to_2d(means, intrinsics, extrinsics, img_size)
    if len(u) == 0:
        return

    if subsample_ratio < 1.0:
        n_keep = max(1, int(len(u) * subsample_ratio))
        sel = np.random.choice(len(u), n_keep, replace=False)
        u, v = u[sel], v[sel]

    fig, ax = _make_scatter_fig(img_size)
    ax.scatter(u, v, c="black", s=dot_size, marker="s", alpha=1.0, linewidths=0)
    _save_close(fig, save_path)


def save_overlay_pointmap(
    means,
    intrinsics,
    extrinsics,
    bg_image,
    save_path,
    img_size=256,
    subsample_ratio=1.0,
    dot_size=3,
    dot_alpha=0.6,
):
    """Black dots overlaid on a grayscale (ImageNet-normalized) input image."""
    u, v, _ = project_gaussians_to_2d(means, intrinsics, extrinsics, img_size)
    if len(u) == 0:
        return

    if subsample_ratio < 1.0:
        stride = max(1, int(round(1.0 / subsample_ratio)))
        n = len(u)
        idx = np.array(
            [np.random.choice(np.arange(start, min(start + stride, n)))
             for start in range(0, n, stride)]
        )
        u, v = u[idx], v[idx]

    bg = bg_image.detach().cpu().float()
    mean = bg.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = bg.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    bg_gray = (bg * std + mean).clamp(0, 1).mean(0).numpy()

    fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
    ax.imshow(
        bg_gray, cmap="gray", vmin=0, vmax=1,
        extent=[0, img_size, img_size, 0], aspect="equal",
    )
    ax.scatter(u, v, c="black", s=dot_size, marker="s", alpha=dot_alpha, linewidths=0)
    ax.set_xlim(0, img_size)
    ax.set_ylim(img_size, 0)
    ax.set_aspect("equal")
    ax.set_axis_off()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def save_depth_pointmap(
    means,
    intrinsics,
    extrinsics,
    save_path,
    img_size=256,
    subsample_ratio=0.4,
    s_min=0.2,
    s_max=10.0,
):
    """Depth-colored pointmap (plasma colormap). Dot size ∝ 1/z² (near=big, bright)."""
    means_np = means.detach().cpu().float().numpy()
    E = extrinsics.detach().cpu().float().numpy()
    K = intrinsics.detach().cpu().float().numpy()

    u, v, z, front = _to_image_coords(means_np, E, K, img_size)
    in_bounds = front & (u >= 0) & (u < img_size) & (v >= 0) & (v < img_size)
    u, v, z = u[in_bounds], v[in_bounds], z[in_bounds]
    if len(u) == 0:
        return

    if subsample_ratio < 1.0:
        n_keep = max(1, int(len(u) * subsample_ratio))
        sel = np.random.choice(len(u), n_keep, replace=False)
        u, v, z = u[sel], v[sel], z[sel]

    z_min, z_max = z.min(), z.max()
    z_norm = (z - z_min) / (z_max - z_min + 1e-8)
    sizes = s_max * (1.0 - z_norm) ** 2.0 + s_min
    colors = cm.get_cmap("plasma_r")(z_norm)[:, :3]
    order = np.argsort(z)[::-1]

    fig, ax = _make_scatter_fig(img_size)
    ax.scatter(u[order], v[order], c=colors[order], s=sizes[order], marker="o", alpha=0.9, linewidths=0)
    _save_close(fig, save_path)


def save_sensitivity_heatmap(
    means,
    gradnorm,
    intrinsics,
    extrinsics,
    context_image,
    save_path,
    img_size=256,
    sigma=6.0,
    alpha=0.55,
):
    """Jet-colormap sensitivity heatmap blended over the context image.

    Red = high sensitivity, blue = low. context_image is a [3, H, W] float
    tensor in [0, 1] (after inverse_normalize).
    """
    u, v, idx = project_gaussians_to_2d(means, intrinsics, extrinsics, img_size)

    gn = gradnorm.detach().cpu().float().numpy()
    heatmap = np.zeros((img_size, img_size), dtype=np.float32)

    if len(idx) > 0:
        gn_proj = gn[idx]
        u_int = np.clip(u.astype(int), 0, img_size - 1)
        v_int = np.clip(v.astype(int), 0, img_size - 1)
        # Max-accumulate: keep the highest sensitivity per pixel.
        np.maximum.at(heatmap, (v_int, u_int), gn_proj)

    heatmap = gaussian_filter(heatmap, sigma=sigma)
    hmax = heatmap.max()
    if hmax > 0:
        heatmap = heatmap / hmax

    heat_rgb = cm.get_cmap("jet")(heatmap)[:, :, :3]  # [H, W, 3]

    img_np = context_image.detach().cpu().float().numpy()  # [3, H, W]
    img_np = np.clip(np.transpose(img_np, (1, 2, 0)), 0.0, 1.0)  # [H, W, 3]

    blended = np.clip(alpha * heat_rgb + (1.0 - alpha) * img_np, 0.0, 1.0)

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.imsave(save_path, blended)
    return blended


def save_masked_sensitivity_heatmap(blended_heatmap, mask2d, save_path):
    """White-out pruned pixels on an existing heatmap using the 2D mask.

    blended_heatmap: [H, W, 3] float numpy from save_sensitivity_heatmap.
    mask2d: [H, W] float numpy, 1 = kept, 0 = pruned → pruned pixels become white.
    """
    m = mask2d[..., None]  # [H, W, 1]
    result = np.clip(blended_heatmap * m + (1.0 - m), 0.0, 1.0)
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.imsave(save_path, result)
