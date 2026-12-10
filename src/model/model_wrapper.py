import copy
import csv
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable

import moviepy.editor as mpy
import torch
import wandb
from einops import pack, rearrange, repeat
from jaxtyping import Float
from lightning.pytorch import LightningModule
from lightning.pytorch.loggers.wandb import WandbLogger
from lightning.pytorch.utilities import rank_zero_only
from tabulate import tabulate
from torch import Tensor, nn
from torch_kmeans import KMeans

from ..dataset.data_module import get_data_shim
from ..dataset.types import BatchedExample
from ..evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from ..global_cfg import get_cfg
from ..loss import Loss
from ..loss.loss_point import Regr3D
from ..misc.benchmarker import Benchmarker
from ..misc.cam_utils import update_pose
from ..misc.image_io import save_image, save_video
from ..misc.LocalLogger import LOG_PATH, LocalLogger
from ..misc.nn_module_tools import convert_to_buffer
from ..misc.step_tracker import StepTracker
from ..misc.utils import inverse_normalize, vis_depth_map, get_overlap_tag
from ..visualization.annotation import add_label
from ..visualization.camera_trajectory.interpolation import (
    interpolate_extrinsics,
    interpolate_intrinsics,
)
from ..visualization.camera_trajectory.rotation import generate_rotation_trajectory
from ..visualization.camera_trajectory.wobble import (
    generate_wobble,
    generate_wobble_transformation,
)
from ..visualization.layout import hcat, vcat
from ..visualization.pointmaps import (
    get_cluster_colors,
    save_binary_mask_pointmap,
    save_bw_pointmap,
    save_depth_pointmap,
    save_importance_barchart,
    save_overlay_pointmap,
    save_quota_strips,
    save_segmentation_pointmap,
    save_masked_sensitivity_heatmap,
    save_sensitivity_heatmap,
    save_sensitivity_pointmap,
)
from .decoder.decoder import Decoder, DepthRenderingMode
from .encoder import Encoder
from .encoder.visualization.encoder_visualizer import EncoderVisualizer
from .mask import make_prune_mask
from .ply_export import export_2shade_ply, export_colored_ply, export_heatmap_ply, export_log_heatmap_ply, export_ply, export_pruning_mask_ply, export_redblue_percentile_ply
from .types import Gaussians


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class OptimizerCfg:
    lr: float
    warm_up_steps: int
    backbone_lr_multiplier: float


@dataclass
class TestCfg:
    output_path: Path
    align_pose: bool
    pose_align_steps: int
    rot_opt_lr: float
    trans_opt_lr: float
    compute_scores: bool
    save_image: bool
    save_video: bool
    save_compare: bool
    fractions_to_prune: list
    # Output organisation
    dataset_name: str = ""
    # Optional scene filter; empty string = run all scenes
    scene_filter: str = ""
    # Toggle detailed pointmap visualisations (can be slow)
    save_pointmaps: bool = True
    # Export Gaussian splats to PLY
    save_ply: bool = False
    # Stop after this many scenes (-1 = unlimited)
    max_scenes: int = 5
    # Pruning hyperparameters (K-means regions, per-region retention ratio)
    num_clusters: int = 10
    keep_ratio: float = 0.1


@dataclass
class TrainCfg:
    depth_mode: DepthRenderingMode | None
    extended_visualization: bool
    print_log_every_n_steps: int
    distiller: str
    distill_max_steps: int
    # Pruning hyperparameters (K-means regions, per-region retention ratio)
    num_clusters: int = 10
    keep_ratio: float = 0.20
    # Per-step pruning fraction is sampled from U(prune_frac_min, prune_frac_max)
    prune_frac_min: float = 0.2
    prune_frac_max: float = 0.8
    # Weight of the SENSITIVE self-distillation loss
    distill_weight: float = 0.01


@runtime_checkable
class TrajectoryFn(Protocol):
    def __call__(
        self,
        t: Float[Tensor, " t"],
    ) -> tuple[
        Float[Tensor, "batch view 4 4"],
        Float[Tensor, "batch view 3 3"],
    ]:
        pass


# ---------------------------------------------------------------------------
# Gaussian helpers
# ---------------------------------------------------------------------------


def apply_mask(g, mask):
    mask_exp = mask.unsqueeze(-1).unsqueeze(-1)
    g.means = g.means * mask.unsqueeze(-1)
    g.covariances = g.covariances * mask_exp
    g.harmonics = g.harmonics * mask.unsqueeze(-1).unsqueeze(-1)
    g.opacities = g.opacities * mask
    return g


def apply_mask_with_scale(g, mask):
    g.means = g.means * mask.unsqueeze(-1)
    g.harmonics = g.harmonics * mask.unsqueeze(-1).unsqueeze(-1)
    g.opacities = g.opacities * mask
    g.scales = g.scales * mask.unsqueeze(-1)
    return g


def update_gaussians(
    gaussians_copied,
    gaussians_2,
    false_mask_stack_1,
    true_mask_stack_1,
    false_mask_stack_2,
    true_mask_stack_2,
):
    false_mask_full = torch.cat([false_mask_stack_1, false_mask_stack_2], dim=1)
    true_mask_full = torch.cat([true_mask_stack_1, true_mask_stack_2], dim=1)
    retain_mask_copied = (~false_mask_full) & (~true_mask_full)
    g1 = apply_mask(gaussians_copied, retain_mask_copied)
    g2 = apply_mask(gaussians_2, true_mask_full)
    return Gaussians(
        means=torch.cat([g1.means, g2.means], dim=1),
        covariances=torch.cat([g1.covariances, g2.covariances], dim=1),
        harmonics=torch.cat([g1.harmonics, g2.harmonics], dim=1),
        opacities=torch.cat([g1.opacities, g2.opacities], dim=1),
    )


def concat_gaussians(gaussian_list):
    """Concatenate a list of Gaussians along the N (per-Gaussian) dimension."""
    cls = gaussian_list[0].__class__
    return cls(
        means=torch.cat([g.means for g in gaussian_list], dim=1),
        opacities=torch.cat([g.opacities for g in gaussian_list], dim=1),
        covariances=torch.cat([g.covariances for g in gaussian_list], dim=1),
        harmonics=torch.cat([g.harmonics for g in gaussian_list], dim=1),
    )


# ---------------------------------------------------------------------------
# ModelWrapper
# ---------------------------------------------------------------------------


class ModelWrapper(LightningModule):
    logger: Optional[WandbLogger]
    encoder: nn.Module
    encoder_visualizer: Optional[EncoderVisualizer]
    decoder: Decoder
    losses: nn.ModuleList
    optimizer_cfg: OptimizerCfg
    test_cfg: TestCfg
    train_cfg: TrainCfg
    step_tracker: StepTracker | None

    def __init__(
        self,
        optimizer_cfg: OptimizerCfg,
        test_cfg: TestCfg,
        train_cfg: TrainCfg,
        encoder: Encoder,
        encoder_visualizer: Optional[EncoderVisualizer],
        decoder: Decoder,
        losses: list[Loss],
        step_tracker: StepTracker | None,
        distiller: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.optimizer_cfg = optimizer_cfg
        self.test_cfg = test_cfg
        self.train_cfg = train_cfg
        self.step_tracker = step_tracker
        self.timer = []

        self.encoder = encoder
        self.encoder_visualizer = encoder_visualizer
        self.decoder = decoder
        self.data_shim = get_data_shim(self.encoder)
        self.losses = nn.ModuleList(losses)

        self.distiller = distiller
        self.distiller_loss = None
        if self.distiller is not None:
            convert_to_buffer(self.distiller, persistent=False)
            self.distiller_loss = Regr3D()

        self.benchmarker = Benchmarker()
        self._scene_metrics: dict[str, list[dict]] = {}

        # ── RSS/mask overhead profiling (enabled via env var SENSITIVE_TIMING=1) ──
        # Measures, per iteration, (a) total wall-time and (b) the time spent on the
        # "gradient computation → clustering → mask construction" overhead so the
        # ratio overhead/total can be reported. See run_timing_{train,test}.sh.
        self._timing_enabled = os.environ.get("SENSITIVE_TIMING", "0") == "1"
        self._train_timing_records: list[tuple[float, float]] = []  # (total_s, overhead_s)
        self._test_timing_records: list[tuple[float, float]] = []
        self._train_overhead_accum = 0.0
        self._test_overhead_accum = 0.0
        self._test_compute_accum = 0.0    # test: pure model compute (excludes disk saving)
        self._last_batch_end = None       # for measuring dataloader/sampling wait
        self._train_step_end_time = None  # for measuring backward + optimizer time
        self._train_iter_t0 = None        # start of training_step, for full-iter total

    # ------------------------------------------------------------------
    # RSS / mask overhead profiling helpers
    # ------------------------------------------------------------------

    def _t_begin(self):
        """Return a synchronized start timestamp, or None when profiling is off."""
        if not self._timing_enabled:
            return None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def _t_end(self, t0, accum_attr: str) -> None:
        """Add the elapsed (synchronized) time since ``t0`` into an accumulator."""
        if not self._timing_enabled or t0 is None:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        setattr(self, accum_attr, getattr(self, accum_attr) + (time.perf_counter() - t0))

    def _t_end_multi(self, t0, *accum_attrs: str) -> None:
        """Add the elapsed (synchronized) time since ``t0`` into several accumulators.

        Used in test_step so a region counted as RSS/mask overhead is also counted
        into the total model-compute accumulator with a single synchronize.
        """
        if not self._timing_enabled or t0 is None:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        for a in accum_attrs:
            setattr(self, a, getattr(self, a) + dt)

    def _flush_timing(self, records, path: str, label: str) -> None:
        """Write per-iteration timings plus averages and the overhead ratio to ``path``.

        Overwrites the file on every call so results are always current even if the
        run is interrupted before the configured number of iterations completes.
        """
        if not records:
            return
        n = len(records)
        avg_total = sum(t for t, _ in records) / n
        avg_over = sum(o for _, o in records) / n
        ratio = avg_over / avg_total if avg_total > 0 else float("nan")
        lines = [
            f"=== {label} TIMING SUMMARY ===",
            f"iterations_recorded: {n}",
            f"avg_total_per_iter_s: {avg_total:.6f}",
            f"avg_grad_to_mask_overhead_s: {avg_over:.6f}",
            f"overhead_ratio (overhead / total): {ratio:.6f}",
            f"overhead_percent: {100.0 * ratio:.2f}%",
            "",
            "per_iteration:  idx        total_s     overhead_s        ratio",
        ]
        for i, (t, o) in enumerate(records):
            r = o / t if t > 0 else float("nan")
            lines.append(f"{i:12d}  {t:12.6f}  {o:12.6f}  {r:10.4f}")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            f.write("\n".join(lines) + "\n")

    def _lap(self, label: str, t_prev):
        """Print the (synchronized) time since ``t_prev`` for a labeled sub-step.

        Returns the new timestamp so calls can be chained to break a step into
        segments. No-op (returns None) when profiling is disabled.
        """
        if not self._timing_enabled or t_prev is None:
            return None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.perf_counter()
        print(f"    [bottleneck] {label:<34s} {now - t_prev:8.4f}s")
        return now

    # ── Dataloader / backward timing via Lightning batch hooks ──
    def on_train_batch_start(self, batch, batch_idx):
        if not self._timing_enabled:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.perf_counter()
        if self._last_batch_end is not None:
            # Gap since the previous optimizer step finished = time the trainer spent
            # waiting for the dataloader to produce this batch (dataset sampling + IO
            # + collate), assuming workers could not fully prefetch it in the shadow
            # of the previous step's compute.
            print(f"    [bottleneck] {'dataloader/sampling wait':<34s} {now - self._last_batch_end:8.4f}s")

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if not self._timing_enabled:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.perf_counter()
        if self._train_step_end_time is not None:
            # Time between training_step returning and the optimizer step finishing.
            print(f"    [bottleneck] {'backward + optimizer step':<34s} {now - self._train_step_end_time:8.4f}s")
        # Record the FULL iteration time (forward + backward + optimizer), so the
        # training "total" is a true per-iteration wall time comparable to inference.
        if self._train_iter_t0 is not None:
            full_total = now - self._train_iter_t0
            self._train_timing_records.append((full_total, self._train_overhead_accum))
            self._flush_timing(
                self._train_timing_records,
                os.environ.get("SENSITIVE_TIMING_TRAIN_FILE", "timing_train.txt"),
                "TRAINING (full iteration: fwd + bwd + optim)",
            )
            print(
                f"[timing] train iter {len(self._train_timing_records)}: "
                f"full_iter={full_total:.4f}s  grad->mask overhead={self._train_overhead_accum:.4f}s  "
                f"ratio={self._train_overhead_accum / full_total:.4f}"
            )
        self._last_batch_end = now

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_step(self, batch, batch_idx):
        # Profiling: start the per-iteration timer and reset the overhead accumulator.
        if self._timing_enabled:
            self._train_overhead_accum = 0.0
            print(f"[bottleneck] ── train step (global_step={self.global_step}) breakdown ──")
        _iter_t0 = self._t_begin()
        self._train_iter_t0 = _iter_t0  # for full-iteration total in on_train_batch_end
        _t = _iter_t0  # running timestamp for per-segment laps

        # Merge batches from multiple dataloaders.
        self.encoder.gs_params_head_type = "dpt_gs"
        if isinstance(batch, list):
            batch_combined = None
            for batch_per_dl in batch:
                if batch_combined is None:
                    batch_combined = batch_per_dl
                else:
                    for k in batch_combined.keys():
                        if isinstance(batch_combined[k], list):
                            batch_combined[k] += batch_per_dl[k]
                        elif isinstance(batch_combined[k], dict):
                            for kk in batch_combined[k].keys():
                                batch_combined[k][kk] = torch.cat(
                                    [batch_combined[k][kk], batch_per_dl[k][kk]], dim=0
                                )
                        else:
                            raise NotImplementedError
            batch = batch_combined

        batch: BatchedExample = self.data_shim(batch)
        _, _, _, h, w = batch["target"]["image"].shape
        _t = self._lap("data_shim + batch prep", _t)

        visualization_dump = {} if self.distiller is not None else None
        gaussians, gaussians_w_scale = self.encoder(
            batch["context"], self.global_step, visualization_dump=visualization_dump
        )
        _t = self._lap("base encoder forward (dpt_gs)", _t)

        # Detach means and re-attach with grad to compute RSS.
        gaussians_copied = copy.copy(gaussians)
        gaussians_copied.means = gaussians.means.detach().clone().requires_grad_(True)
        gaussians_copied.means.retain_grad()

        output = self.decoder.forward(
            gaussians_copied,
            batch["context"]["extrinsics"],
            batch["context"]["intrinsics"],
            batch["context"]["near"],
            batch["context"]["far"],
            (h, w),
            depth_mode=self.train_cfg.depth_mode,
        )
        _t = self._lap("RSS context render", _t)

        # ── Overhead region begin: RSS gradient → clustering → mask construction ──
        _ovh_t0 = self._t_begin()

        test_output = torch.autograd.grad(
            (output.color**2).mean(), gaussians_copied.means, retain_graph=True
        )
        grad = test_output[0].norm(dim=-1, keepdim=False)
        grad_min = grad.amin(dim=1, keepdim=True)
        grad_max = grad.amax(dim=1, keepdim=True)
        grad_norm = (grad - grad_min) / (grad_max - grad_min + 1e-8)
        _t = self._lap("RSS autograd.grad (d color^2/d means)", _t)

        gradnorm = grad_norm
        means = gaussians_copied.means
        if gradnorm.ndim == 2:
            gradnorm = gradnorm.unsqueeze(-1)

        features = means  # [B, N, 3]
        B, N, D = features.shape
        num_clusters = self.train_cfg.num_clusters
        representative_gauss_fraction = self.train_cfg.keep_ratio
        half = N // 2
        device = features.device
        img_size = batch["context"]["image"].shape[3]

        mask1, mask2 = [], []
        false_mask_stack_1, false_mask_stack_2 = [], []
        true_mask_stack_1, true_mask_stack_2 = [], []

        fraction_to_prune = random.uniform(self.train_cfg.prune_frac_min, self.train_cfg.prune_frac_max)

        for b in range(B):
            data = features[b].unsqueeze(0)
            grad_b = gradnorm[b].squeeze(-1)

            kmeans = KMeans(n_clusters=num_clusters, mode="euclidean", verbose=False, device=device)
            cluster_labels = kmeans.fit_predict(data).squeeze(0)

            cluster_means = torch.zeros(num_clusters, device=device)
            for k in range(num_clusters):
                mk = cluster_labels == k
                cluster_means[k] = grad_b[mk].mean() if mk.any() else 0.0

            budget = int(fraction_to_prune * 256 * 256)
            img1_mask, _, _, false_mask_1, true_mask_1 = make_prune_mask(
                cluster_means, cluster_labels[:half], gradnorm[b][:half], budget,
                keep_ratio=representative_gauss_fraction,
            )
            img2_mask, _, _, false_mask_2, true_mask_2 = make_prune_mask(
                cluster_means, cluster_labels[half:], gradnorm[b][half:], budget,
                keep_ratio=representative_gauss_fraction,
            )
            mask1.append(img1_mask.reshape(1, img_size, img_size).float().to(device))
            mask2.append(img2_mask.reshape(1, img_size, img_size).float().to(device))
            false_mask_stack_1.append(false_mask_1)
            false_mask_stack_2.append(false_mask_2)
            true_mask_stack_1.append(true_mask_1)
            true_mask_stack_2.append(true_mask_2)

        mask1 = torch.stack(mask1)
        mask2 = torch.stack(mask2)
        false_mask_stack_1 = torch.stack(false_mask_stack_1)
        false_mask_stack_2 = torch.stack(false_mask_stack_2)
        true_mask_stack_1 = torch.stack(true_mask_stack_1)
        true_mask_stack_2 = torch.stack(true_mask_stack_2)

        # ── Overhead region end ──
        self._t_end(_ovh_t0, "_train_overhead_accum")
        _t = self._lap("KMeans + make_prune_mask", _t)

        self.encoder.gs_params_head_type = "dpt_delta_gs"
        gaussians_2, gaussians_2_w_scales = self.encoder(
            batch["context"], self.global_step,
            visualization_dump=visualization_dump, mask1=0 * mask1, mask2=0 * mask2,
        )
        _t = self._lap("delta encoder forward (dpt_delta_gs)", _t)

        # SENSITIVE loss: match delta-head predictions to base-head on pruned regions.
        mask_full = torch.stack([mask1, mask2], dim=-1)
        mask_full = mask_full.reshape(mask_full.shape[0], -1).bool()

        diff_means = (gaussians_2.means - gaussians_copied.means) ** 2
        mask_means = mask_full.unsqueeze(-1).float()
        means_loss = (diff_means * mask_means).sum() / mask_means.sum()

        covs1 = gaussians_2.covariances
        covs2 = gaussians_copied.covariances
        _, S1, _ = torch.linalg.svd(covs1)
        _, S2, _ = torch.linalg.svd(covs2)
        Sigma1 = torch.sqrt(S1)
        Sigma2 = torch.sqrt(S2)
        mask_expanded_cov = mask_full.unsqueeze(-1)
        scale_loss = ((Sigma1 - Sigma2) ** 2 * mask_expanded_cov).sum() / mask_expanded_cov.sum()

        mask_expanded_harm = mask_full.unsqueeze(-1).unsqueeze(-1).float()
        harm_loss = (
            (gaussians_2.harmonics - gaussians_copied.harmonics) ** 2 * mask_expanded_harm
        ).sum() / mask_expanded_harm.sum()

        mask_expanded_opa = mask_full.float()
        opa_loss = (
            (gaussians_2.opacities - gaussians_copied.opacities) ** 2 * mask_expanded_opa
        ).sum() / mask_expanded_opa.sum()

        additional_loss = means_loss + scale_loss + harm_loss + opa_loss
        _t = self._lap("SENSITIVE loss (SVD + diffs)", _t)

        gaussians_2 = apply_mask(gaussians_2, mask_full)

        output = self.decoder.forward(
            gaussians_2,
            batch["target"]["extrinsics"],
            batch["target"]["intrinsics"],
            batch["target"]["near"],
            batch["target"]["far"],
            (h, w),
            depth_mode=self.train_cfg.depth_mode,
        )
        _t = self._lap("target render", _t)

        target_gt = batch["target"]["image"]
        psnr_probabilistic = compute_psnr(
            rearrange(target_gt, "b v c h w -> (b v) c h w"),
            rearrange(output.color, "b v c h w -> (b v) c h w"),
        )
        self.log("train/psnr_probabilistic", psnr_probabilistic.mean())

        total_loss = 0
        for loss_fn in self.losses:
            loss = loss_fn.forward(output, batch, gaussians_2, self.global_step)
            self.log(f"loss/{loss_fn.name}", loss)
            total_loss = total_loss + loss

        total_loss += self.train_cfg.distill_weight * additional_loss
        _t = self._lap("recon losses (mse/lpips)", _t)

        if self.distiller is not None and self.global_step <= self.train_cfg.distill_max_steps:
            with torch.no_grad():
                pseudo_gt1, pseudo_gt2 = self.distiller(batch["context"], False)
            distillation_loss = (
                self.distiller_loss(
                    pseudo_gt1["pts3d"], pseudo_gt2["pts3d"],
                    visualization_dump["means"][:, 0].squeeze(-2),
                    visualization_dump["means"][:, 1].squeeze(-2),
                    pseudo_gt1["conf"], pseudo_gt2["conf"], disable_view1=False,
                ) * 0.1
            )
            self.log("loss/distillation_loss", distillation_loss)
            total_loss = total_loss + distillation_loss

        self.log("loss/total", total_loss)

        if self.global_rank == 0 and self.global_step % self.train_cfg.print_log_every_n_steps == 0:
            print(
                f"train step {self.global_step}; "
                f"scene = {[x[:20] for x in batch['scene']]}; "
                f"context = {batch['context']['index'].tolist()}; "
                f"loss = {total_loss:.6f}"
            )
        self.log("info/global_step", self.global_step)

        if self.step_tracker is not None:
            self.step_tracker.set_step(self.global_step)

        # Profiling: mark the end of the forward pass. The full-iteration record
        # (forward + backward + optimizer) is written in on_train_batch_end, since
        # backward happens after training_step returns.
        if self._timing_enabled:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._train_step_end_time = time.perf_counter()
            self._lap("training_step forward TOTAL", _iter_t0)

        return total_loss

    # ------------------------------------------------------------------
    # Testing
    # ------------------------------------------------------------------

    def _scene_output_dir(self, scene: str, fraction: float) -> Path:
        """Return the organised output directory for a given scene and pruning fraction."""
        dataset_name = self.test_cfg.dataset_name or "output"
        return self.test_cfg.output_path / dataset_name / f"prune_{fraction:.2f}" / scene

    def test_step(self, batch, batch_idx):
        (scene,) = batch["scene"]

        # Optional scene filter: comma-separated list of scene IDs, or a single ID.
        if self.test_cfg.scene_filter:
            allowed = {s.strip() for s in self.test_cfg.scene_filter.split(",")}
            if scene not in allowed:
                return

        # Scene limit: stop once we've processed max_scenes scenes.
        n_done = getattr(self, "_n_scenes_done", 0)
        if self.test_cfg.max_scenes > 0 and n_done >= self.test_cfg.max_scenes:
            self.trainer.should_stop = True
            return

        scene_limit = self.test_cfg.max_scenes if self.test_cfg.max_scenes > 0 else '∞'
        fractions_to_prune = [float(f) for f in self.test_cfg.fractions_to_prune]

        print(f"\n{'='*60}")
        print(f"[{n_done + 1}/{scene_limit}] SCENE: {scene}")
        print(f"  fractions: {fractions_to_prune}")
        print(f"{'='*60}")

        # Profiling: reset accumulators. "total" is measured as pure model compute
        # (encoder + RSS + KMeans + mask + render), NOT wall-clock, so disk saving
        # never inflates it. When timing, saving is skipped entirely by default.
        if self._timing_enabled:
            self._test_overhead_accum = 0.0
            self._test_compute_accum = 0.0
        _iter_t0 = self._t_begin()
        _timing_nosave = self._timing_enabled and os.environ.get("SENSITIVE_TIMING_NOSAVE", "1") == "1"

        print(f"  [1/8] data_shim ...")
        batch: BatchedExample = self.data_shim(batch)

        b, v, _, h, w = batch["target"]["image"].shape
        assert b == 1

        # scene_dir_0: for fraction-independent outputs (context, RSS, pointmaps…)
        scene_dir_0 = self._scene_output_dir(scene, fractions_to_prune[0])
        # per-fraction gaussian accumulator lists
        gaussians_per_frac = {frac: [] for frac in fractions_to_prune}

        # ── REBUTTAL_SIGGRAPH: clean export of context views, target GT, rendered target ──
        rebuttal_dir = Path("REBUTTAL_SIGGRAPH") / scene
        if not _timing_nosave:
            for _v_idx in range(batch["context"]["image"].shape[1]):
                save_image(
                    inverse_normalize(batch["context"]["image"][0, _v_idx]),
                    str(rebuttal_dir / "context" / f"context_{_v_idx:02d}.png"),
                )

        self.encoder.gs_params_head_type = "dpt_gs"
        ply_all_means, ply_all_scales, ply_all_rotations, ply_all_harmonics, ply_all_opacities, ply_all_labels = [], [], [], [], [], []
        ply_all_gradnorms: list = []
        ply_all_keep_masks: dict[float, list] = {frac: [] for frac in fractions_to_prune}

        num_context_images = batch["context"]["image"].shape[1]
        step = 2
        num_pairs = (num_context_images + step - 1) // step

        for start_idx in range(0, num_context_images, step):
            pair_idx = start_idx // step
            end_idx = start_idx + step
            print(f"  [2/8] encoder forward  (context pair {pair_idx+1}/{num_pairs}, views {start_idx}-{end_idx-1}) ...")
            batch_context = {
                k: (v[:, start_idx:end_idx] if isinstance(v, torch.Tensor) and v.ndim > 1 else v)
                for k, v in batch["context"].items()
            }

            start = time.time()
            _enc1_t0 = self._t_begin()
            with self.benchmarker.time("encoder"):
                gaussians, gaussian_w_scales = self.encoder(batch_context, self.global_step)
            self._t_end_multi(_enc1_t0, "_test_compute_accum")

            print(f"  [3/8] RSS computation (render + autograd) ...")
            # ── Overhead region: RSS gradient computation ──
            _ovh_grad_t0 = self._t_begin()
            # Compute Rendering-based Sensitivity Score (RSS).
            with torch.set_grad_enabled(True):
                gaussians_copied = copy.copy(gaussians)
                gaussians_copied.means = gaussians.means.detach().clone().requires_grad_(True)
                gaussians_copied.means.retain_grad()

                output = self.decoder.forward(
                    gaussians_copied,
                    batch_context["extrinsics"],
                    batch_context["intrinsics"],
                    batch_context["near"],
                    batch_context["far"],
                    (h, w),
                )

                test_output = torch.autograd.grad(
                    (output.color**2).mean(), gaussians_copied.means, retain_graph=True
                )
                grad = test_output[0].norm(dim=-1, keepdim=False)
            # ── Overhead region end: RSS gradient computation ──
            self._t_end_multi(_ovh_grad_t0, "_test_overhead_accum", "_test_compute_accum")

            # Save context images and the context-view render (skipped while timing).
            if not _timing_nosave:
                print(f"  [3/8] RSS done. Saving context images + context-view render ...")
                for v_idx in range(batch_context["image"].shape[1]):
                    ctx_img = inverse_normalize(batch_context["image"][0, v_idx])
                    save_image(
                        ctx_img,
                        str(scene_dir_0 / "context" / f"ctx_{start_idx:02d}_view{v_idx:02d}.png"),
                    )
                save_image(
                    output.color[0, 0],
                    str(scene_dir_0 / "rendered" / f"ctx_{start_idx:02d}.png"),
                )

            grad_min = grad.amin(dim=1, keepdim=True)
            grad_max = grad.amax(dim=1, keepdim=True)
            grad_norm = (grad - grad_min) / (grad_max - grad_min + 1e-8)

            gradnorm = grad_norm
            means = gaussians_copied.means
            if gradnorm.ndim == 2:
                gradnorm = gradnorm.unsqueeze(-1)

            features = means  # [B, N, 3]
            B, N, D = features.shape
            num_clusters = self.test_cfg.num_clusters
            representative_gauss_fraction = self.test_cfg.keep_ratio
            half = N // 2
            device = features.device
            img_size = batch["context"]["image"].shape[3]

            print(f"  [4/8] KMeans clustering ({num_clusters} clusters, N={N} gaussians) ...")
            # ── Overhead region: KMeans clustering ──
            _ovh_km_t0 = self._t_begin()
            # Step 1: KMeans clustering — run once, reused across all budgets.
            saved_cluster_labels, saved_cluster_means = [], []
            for b_i in range(B):
                data = features[b_i].unsqueeze(0)
                grad_b = gradnorm[b_i].squeeze(-1)
                kmeans = KMeans(n_clusters=num_clusters, mode="euclidean", verbose=False, device=device)
                cl = kmeans.fit_predict(data).squeeze(0)
                cm_arr = torch.zeros(num_clusters, device=device)
                for k in range(num_clusters):
                    mk = cl == k
                    cm_arr[k] = grad_b[mk].mean() if mk.any() else 0.0
                saved_cluster_labels.append(cl)
                saved_cluster_means.append(cm_arr)
            # ── Overhead region end: KMeans clustering ──
            self._t_end_multi(_ovh_km_t0, "_test_overhead_accum", "_test_compute_accum")

            # Step 2: Pointmap visualisations (optional).
            ctx_heatmaps: dict = {}  # keyed by (b_i, view_idx) → [H,W,3] numpy
            if self.test_cfg.save_pointmaps:
                print(f"  [5/8] Saving pointmap visualisations (RSS, segmentation, depth, masks, overlays, gradients) ...")
                cluster_colors_arr = get_cluster_colors(num_clusters)
                for b_i in range(B):
                    cl = saved_cluster_labels[b_i]
                    cm_b = saved_cluster_means[b_i]
                    pm = scene_dir_0 / "pointmaps"

                    save_sensitivity_pointmap(
                        means=gaussians_copied.means[b_i, :half],
                        gradnorm=gradnorm[b_i, :half].squeeze(-1),
                        intrinsics=batch_context["intrinsics"][b_i, 0],
                        extrinsics=batch_context["extrinsics"][b_i, 0],
                        save_path=str(pm / "rss" / f"rss_img1_{start_idx:02d}.png"),
                        img_size=img_size,
                    )
                    ctx_heatmaps[(b_i, 0)] = save_sensitivity_heatmap(
                        means=gaussians_copied.means[b_i, :half],
                        gradnorm=gradnorm[b_i, :half].squeeze(-1),
                        intrinsics=batch_context["intrinsics"][b_i, 0],
                        extrinsics=batch_context["extrinsics"][b_i, 0],
                        context_image=inverse_normalize(batch_context["image"][b_i, 0]),
                        save_path=str(pm / "rss" / f"rss_heatmap_img1_{start_idx:02d}.png"),
                        img_size=img_size,
                    )
                    save_sensitivity_pointmap(
                        means=gaussians_copied.means[b_i, half:],
                        gradnorm=gradnorm[b_i, half:].squeeze(-1),
                        intrinsics=batch_context["intrinsics"][b_i, 1],
                        extrinsics=batch_context["extrinsics"][b_i, 1],
                        save_path=str(pm / "rss" / f"rss_img2_{start_idx:02d}.png"),
                        img_size=img_size,
                    )
                    ctx_heatmaps[(b_i, 1)] = save_sensitivity_heatmap(
                        means=gaussians_copied.means[b_i, half:],
                        gradnorm=gradnorm[b_i, half:].squeeze(-1),
                        intrinsics=batch_context["intrinsics"][b_i, 1],
                        extrinsics=batch_context["extrinsics"][b_i, 1],
                        context_image=inverse_normalize(batch_context["image"][b_i, 1]),
                        save_path=str(pm / "rss" / f"rss_heatmap_img2_{start_idx:02d}.png"),
                        img_size=img_size,
                    )
                    save_segmentation_pointmap(
                        means=gaussians_copied.means[b_i, :half],
                        cluster_labels=cl[:half],
                        cluster_colors_arr=cluster_colors_arr,
                        intrinsics=batch_context["intrinsics"][b_i, 0],
                        extrinsics=batch_context["extrinsics"][b_i, 0],
                        save_path=str(pm / "segmentation" / f"seg_img1_{start_idx:02d}.png"),
                        img_size=img_size,
                    )
                    save_segmentation_pointmap(
                        means=gaussians_copied.means[b_i, half:],
                        cluster_labels=cl[half:],
                        cluster_colors_arr=cluster_colors_arr,
                        intrinsics=batch_context["intrinsics"][b_i, 1],
                        extrinsics=batch_context["extrinsics"][b_i, 1],
                        save_path=str(pm / "segmentation" / f"seg_img2_{start_idx:02d}.png"),
                        img_size=img_size,
                    )
                    save_importance_barchart(
                        cluster_means_tensor=cm_b,
                        cluster_colors_arr=cluster_colors_arr,
                        save_path=str(pm / "importance" / f"importance_{start_idx:02d}.png"),
                    )
                    save_depth_pointmap(
                        means=gaussians_copied.means[b_i, :half],
                        intrinsics=batch_context["intrinsics"][b_i, 1],
                        extrinsics=batch_context["extrinsics"][b_i, 1],
                        save_path=str(pm / "depth" / f"depth_img1_{start_idx:02d}.png"),
                        img_size=img_size,
                    )
                    save_depth_pointmap(
                        means=gaussians_copied.means[b_i, half:],
                        intrinsics=batch_context["intrinsics"][b_i, 0],
                        extrinsics=batch_context["extrinsics"][b_i, 0],
                        save_path=str(pm / "depth" / f"depth_img2_{start_idx:02d}.png"),
                        img_size=img_size,
                    )
                    save_bw_pointmap(
                        means=gaussians_copied.means[b_i, :half],
                        intrinsics=batch_context["intrinsics"][b_i, 1],
                        extrinsics=batch_context["extrinsics"][b_i, 1],
                        save_path=str(pm / "depth" / f"bw_img1_{start_idx:02d}.png"),
                        img_size=img_size, dot_size=2,
                    )
                    save_bw_pointmap(
                        means=gaussians_copied.means[b_i, half:],
                        intrinsics=batch_context["intrinsics"][b_i, 0],
                        extrinsics=batch_context["extrinsics"][b_i, 0],
                        save_path=str(pm / "depth" / f"bw_img2_{start_idx:02d}.png"),
                        img_size=img_size, dot_size=2,
                    )

                    # Multi-budget visualisations.
                    for budget_frac in [1.0, 0.9, 0.8, 0.6, 0.5, 0.4, 0.2]:
                        prune_frac = 1.0 - budget_frac
                        budget_count = int(prune_frac * img_size * img_size)
                        budget_label = int(budget_frac * 100)

                        img1_mask_bv, _, _, _, _ = make_prune_mask(
                            cm_b, cl[:half], gradnorm[b_i][:half], budget_count,
                            keep_ratio=representative_gauss_fraction,
                        )
                        img2_mask_bv, _, _, _, _ = make_prune_mask(
                            cm_b, cl[half:], gradnorm[b_i][half:], budget_count,
                            keep_ratio=representative_gauss_fraction,
                        )

                        save_quota_strips(
                            cluster_means_tensor=cm_b,
                            cluster_colors_arr=cluster_colors_arr,
                            save_path=str(pm / "quota" / f"quota_budget{budget_label}pct_{start_idx:02d}.png"),
                        )
                        save_binary_mask_pointmap(
                            means=gaussians_copied.means[b_i, :half],
                            keep_mask_bool=img1_mask_bv.bool(),
                            intrinsics=batch_context["intrinsics"][b_i, 0],
                            extrinsics=batch_context["extrinsics"][b_i, 0],
                            save_path=str(pm / "masks" / f"binary_budget{budget_label}pct_img1_{start_idx:02d}.png"),
                            img_size=img_size,
                        )
                        save_binary_mask_pointmap(
                            means=gaussians_copied.means[b_i, half:],
                            keep_mask_bool=img2_mask_bv.bool(),
                            intrinsics=batch_context["intrinsics"][b_i, 1],
                            extrinsics=batch_context["extrinsics"][b_i, 1],
                            save_path=str(pm / "masks" / f"binary_budget{budget_label}pct_img2_{start_idx:02d}.png"),
                            img_size=img_size,
                        )

                        retained_1 = img1_mask_bv.bool()
                        save_sensitivity_pointmap(
                            means=gaussians_copied.means[b_i, :half][retained_1],
                            gradnorm=gradnorm[b_i, :half].squeeze(-1)[retained_1],
                            intrinsics=batch_context["intrinsics"][b_i, 0],
                            extrinsics=batch_context["extrinsics"][b_i, 0],
                            save_path=str(scene_dir_0 / "gradients" / f"budget{budget_label}pct_img1_{start_idx:02d}.png"),
                            img_size=img_size,
                        )
                        save_sensitivity_pointmap(
                            means=gaussians_copied.means[b_i, :half][retained_1],
                            gradnorm=gradnorm[b_i, :half].squeeze(-1)[retained_1],
                            intrinsics=batch_context["intrinsics"][b_i, 0],
                            extrinsics=batch_context["extrinsics"][b_i, 0],
                            save_path=str(scene_dir_0 / "gradients" / f"budget{budget_label}pct_img1_{start_idx:02d}_black.png"),
                            img_size=img_size,
                            color_override="black",
                        )
                        retained_2 = img2_mask_bv.bool()
                        save_sensitivity_pointmap(
                            means=gaussians_copied.means[b_i, half:][retained_2],
                            gradnorm=gradnorm[b_i, half:].squeeze(-1)[retained_2],
                            intrinsics=batch_context["intrinsics"][b_i, 1],
                            extrinsics=batch_context["extrinsics"][b_i, 1],
                            save_path=str(scene_dir_0 / "gradients" / f"budget{budget_label}pct_img2_{start_idx:02d}.png"),
                            img_size=img_size,
                        )
                        save_sensitivity_pointmap(
                            means=gaussians_copied.means[b_i, half:][retained_2],
                            gradnorm=gradnorm[b_i, half:].squeeze(-1)[retained_2],
                            intrinsics=batch_context["intrinsics"][b_i, 1],
                            extrinsics=batch_context["extrinsics"][b_i, 1],
                            save_path=str(scene_dir_0 / "gradients" / f"budget{budget_label}pct_img2_{start_idx:02d}_black.png"),
                            img_size=img_size,
                            color_override="black",
                        )

                        # Random-pruning baseline overlay.
                        n_all_1 = gaussians_copied.means[b_i, :half].shape[0]
                        n_keep_rand_1 = max(1, int(budget_frac * n_all_1))
                        rand_idx_1 = torch.randperm(n_all_1, device=device)[:n_keep_rand_1]
                        save_overlay_pointmap(
                            means=gaussians_copied.means[b_i, :half][rand_idx_1],
                            intrinsics=batch_context["intrinsics"][b_i, 0],
                            extrinsics=batch_context["extrinsics"][b_i, 0],
                            bg_image=batch_context["image"][b_i, 0],
                            save_path=str(pm / "random_baseline" / f"rand_budget{budget_label}pct_img1_{start_idx:02d}.png"),
                            img_size=img_size, subsample_ratio=1 / 8, dot_size=3, dot_alpha=1.0,
                        )
                        n_all_2 = gaussians_copied.means[b_i, half:].shape[0]
                        n_keep_rand_2 = max(1, int(budget_frac * n_all_2))
                        rand_idx_2 = torch.randperm(n_all_2, device=device)[:n_keep_rand_2]
                        save_overlay_pointmap(
                            means=gaussians_copied.means[b_i, half:][rand_idx_2],
                            intrinsics=batch_context["intrinsics"][b_i, 1],
                            extrinsics=batch_context["extrinsics"][b_i, 1],
                            bg_image=batch_context["image"][b_i, 1],
                            save_path=str(pm / "random_baseline" / f"rand_budget{budget_label}pct_img2_{start_idx:02d}.png"),
                            img_size=img_size, subsample_ratio=1 / 8, dot_size=3, dot_alpha=0.7,
                        )
                        for sub_label, sub_ratio in [("quarter", 1 / 4), ("eighth", 1 / 8)]:
                            save_overlay_pointmap(
                                means=gaussians_copied.means[b_i, :half][retained_1],
                                intrinsics=batch_context["intrinsics"][b_i, 0],
                                extrinsics=batch_context["extrinsics"][b_i, 0],
                                bg_image=batch_context["image"][b_i, 0],
                                save_path=str(pm / "overlay" / f"overlay_budget{budget_label}pct_{sub_label}_img1_{start_idx:02d}.png"),
                                img_size=img_size, subsample_ratio=sub_ratio, dot_size=3, dot_alpha=0.7,
                            )
                            save_overlay_pointmap(
                                means=gaussians_copied.means[b_i, half:][retained_2],
                                intrinsics=batch_context["intrinsics"][b_i, 1],
                                extrinsics=batch_context["extrinsics"][b_i, 1],
                                bg_image=batch_context["image"][b_i, 1],
                                save_path=str(pm / "overlay" / f"overlay_budget{budget_label}pct_{sub_label}_img2_{start_idx:02d}.png"),
                                img_size=img_size, subsample_ratio=sub_ratio, dot_size=3, dot_alpha=0.7,
                            )

                        # Render from context cameras at this budget.
                        bv_mask1 = img1_mask_bv.reshape(1, img_size, img_size).float().to(device)
                        bv_mask2 = img2_mask_bv.reshape(1, img_size, img_size).float().to(device)
                        bv_mask_full = torch.stack(
                            [torch.stack([bv_mask1]), torch.stack([bv_mask2])], dim=-1
                        )
                        bv_mask_full = bv_mask_full.reshape(bv_mask_full.shape[0], -1).bool()

                        gaussians_budget = Gaussians(
                            means=gaussians_copied.means.detach().clone(),
                            covariances=gaussians_copied.covariances.detach().clone(),
                            harmonics=gaussians_copied.harmonics.detach().clone(),
                            opacities=gaussians_copied.opacities.detach().clone(),
                        )
                        gaussians_budget = apply_mask(gaussians_budget, bv_mask_full)

                        with torch.no_grad():
                            output_budget = self.decoder.forward(
                                gaussians_budget,
                                batch_context["extrinsics"],
                                batch_context["intrinsics"],
                                batch_context["near"],
                                batch_context["far"],
                                (h, w),
                            )
                        save_image(
                            output_budget.color[0, 0],
                            str(scene_dir_0 / "rendered" / f"budget{budget_label}pct_{start_idx:02d}.png"),
                        )

            # [7/8] Base encoder forward — once per pair, shared across all fractions.
            print(f"  [7/8] Base encoder forward (dpt_gs) ...")
            self.encoder.gs_params_head_type = "dpt_gs"
            _enc2_t0 = self._t_begin()
            with self.benchmarker.time("encoder"):
                gaussians_2, gaussian_2_w_scales = self.encoder(batch_context, self.global_step)
            self._t_end_multi(_enc2_t0, "_test_compute_accum")

            gaussian_2_w_scales.means     = gaussian_2_w_scales.means.view(B, -1, 3)
            gaussian_2_w_scales.opacities = gaussian_2_w_scales.opacities.view(B, -1)
            gaussian_2_w_scales.scales    = gaussian_2_w_scales.scales.view(B, -1, 3)
            gaussian_2_w_scales.rotations = gaussian_2_w_scales.rotations.view(B, -1, 4)
            gaussian_2_w_scales.harmonics = gaussian_2_w_scales.harmonics.view(B, N, 3, -1)

            if self.test_cfg.save_ply:
                _fm = gaussian_2_w_scales.means[0].detach().cpu()
                _fs = gaussian_2_w_scales.scales[0].detach().cpu()
                _fr = gaussian_2_w_scales.rotations[0].detach().cpu()
                _fh = gaussian_2_w_scales.harmonics[0].detach().cpu()
                _fo = gaussian_2_w_scales.opacities[0].detach().cpu()
                _fl = saved_cluster_labels[0].detach().cpu()
                _fg = gradnorm[0].squeeze(-1).detach().cpu()  # [N] per-Gaussian sensitivity
                ply_all_means.append(_fm)
                ply_all_scales.append(_fs)
                ply_all_rotations.append(_fr)
                ply_all_harmonics.append(_fh)
                ply_all_opacities.append(_fo)
                ply_all_labels.append(_fl)
                ply_all_gradnorms.append(_fg)
                v1, v2 = start_idx, start_idx + 1
                export_ply(_fm[:half], _fs[:half], _fr[:half], _fh[:half], _fo[:half],
                           scene_dir_0 / "ply" / f"full_gaussians_view{v1:02d}.ply")
                export_ply(_fm[half:], _fs[half:], _fr[half:], _fh[half:], _fo[half:],
                           scene_dir_0 / "ply" / f"full_gaussians_view{v2:02d}.ply")
                export_colored_ply(_fm[:half], _fl[:half], num_clusters,
                                   scene_dir_0 / "ply" / f"full_colored_clusters_view{v1:02d}.ply")
                export_colored_ply(_fm[half:], _fl[half:], num_clusters,
                                   scene_dir_0 / "ply" / f"full_colored_clusters_view{v2:02d}.ply")
                export_heatmap_ply(_fm[:half], _fg[:half],
                                   scene_dir_0 / "ply" / f"full_heatmap_view{v1:02d}.ply")
                export_heatmap_ply(_fm[half:], _fg[half:],
                                   scene_dir_0 / "ply" / f"full_heatmap_view{v2:02d}.ply")
                export_log_heatmap_ply(_fm[:half], _fg[:half],
                                       scene_dir_0 / "ply" / f"log_heatmap_view{v1:02d}.ply")
                export_log_heatmap_ply(_fm[half:], _fg[half:],
                                       scene_dir_0 / "ply" / f"log_heatmap_view{v2:02d}.ply")
                for _p in (10, 20, 30, 40, 50):
                    export_redblue_percentile_ply(_fm[:half], _fg[:half], _p,
                        scene_dir_0 / "ply" / f"top{_p}_redblue_view{v1:02d}.ply")
                    export_redblue_percentile_ply(_fm[half:], _fg[half:], _p,
                        scene_dir_0 / "ply" / f"top{_p}_redblue_view{v2:02d}.ply")
                export_2shade_ply(_fm[:half], _fg[:half],
                                  scene_dir_0 / "ply" / f"2_shade_full_heatmap_view{v1:02d}.ply")
                export_2shade_ply(_fm[half:], _fg[half:],
                                  scene_dir_0 / "ply" / f"2_shade_full_heatmap_view{v2:02d}.ply")

            # Per-fraction: build mask, apply to a copy, accumulate.
            for frac in fractions_to_prune:
                scene_dir_frac = self._scene_output_dir(scene, frac)
                budget = int(frac * img_size * img_size)
                # ── Overhead region: mask construction ──
                _ovh_mask_t0 = self._t_begin()
                mask1_f, mask2_f = [], []
                for b_i in range(B):
                    cl = saved_cluster_labels[b_i]
                    cm_b = saved_cluster_means[b_i]
                    m1, _, _, _, _ = make_prune_mask(cm_b, cl[:half], gradnorm[b_i][:half], budget,
                                                     keep_ratio=representative_gauss_fraction)
                    m2, _, _, _, _ = make_prune_mask(cm_b, cl[half:], gradnorm[b_i][half:], budget,
                                                     keep_ratio=representative_gauss_fraction)
                    mask1_f.append(m1.reshape(1, img_size, img_size).float().to(device))
                    mask2_f.append(m2.reshape(1, img_size, img_size).float().to(device))
                mask1_f = torch.stack(mask1_f)
                mask2_f = torch.stack(mask2_f)
                # ── Overhead region end: mask construction ──
                self._t_end_multi(_ovh_mask_t0, "_test_overhead_accum", "_test_compute_accum")

                if self.test_cfg.save_pointmaps:
                    pm2d = scene_dir_frac / "pointmaps" / "masks2d"
                    pm2d.mkdir(parents=True, exist_ok=True)
                    for b_i in range(B):
                        save_image(mask1_f[b_i], str(pm2d / f"mask2d_img1_{start_idx:02d}.png"))
                        save_image(mask2_f[b_i], str(pm2d / f"mask2d_img2_{start_idx:02d}.png"))
                        # Green (#00FF00) = pruned, black = kept — matches PLY color scheme.
                        h, w = img_size, img_size
                        g1 = torch.zeros(3, h, w)
                        g1[1] = 1.0 - mask1_f[b_i][0]
                        g2 = torch.zeros(3, h, w)
                        g2[1] = 1.0 - mask2_f[b_i][0]
                        save_image(g1, str(pm2d / f"mask2d_img1_{start_idx:02d}_mask_green.png"))
                        save_image(g2, str(pm2d / f"mask2d_img2_{start_idx:02d}_mask_green.png"))

                mask_full_f = torch.stack([mask1_f, mask2_f], dim=-1).reshape(B, -1).bool()
                g2_masked = Gaussians(
                    means=gaussians_2.means.clone(),
                    covariances=gaussians_2.covariances.clone(),
                    harmonics=gaussians_2.harmonics.clone(),
                    opacities=gaussians_2.opacities.clone(),
                )
                g2_masked = apply_mask(g2_masked, mask_full_f)
                gaussians_per_frac[frac].append(g2_masked)

                if self.test_cfg.save_pointmaps and ctx_heatmaps:
                    pm_rss = scene_dir_frac / "pointmaps" / "rss"
                    for b_i in range(B):
                        m1 = mask1_f[b_i][0].detach().cpu().numpy()  # [H, W] float, 1=kept
                        m2 = mask2_f[b_i][0].detach().cpu().numpy()
                        save_masked_sensitivity_heatmap(
                            ctx_heatmaps[(b_i, 0)], m1,
                            str(pm_rss / f"rss_heatmap_masked_img1_{start_idx:02d}.png"),
                        )
                        save_masked_sensitivity_heatmap(
                            ctx_heatmaps[(b_i, 1)], m2,
                            str(pm_rss / f"rss_heatmap_masked_img2_{start_idx:02d}.png"),
                        )

                if self.test_cfg.save_ply:
                    pm1 = mask_full_f[0, :half].detach().cpu()
                    pm2 = mask_full_f[0, half:].detach().cpu()
                    export_ply(_fm[:half][pm1], _fs[:half][pm1], _fr[:half][pm1],
                               _fh[:half][pm1], _fo[:half][pm1],
                               scene_dir_frac / "ply" / f"pruned_gaussians_view{v1:02d}.ply")
                    export_ply(_fm[half:][pm2], _fs[half:][pm2], _fr[half:][pm2],
                               _fh[half:][pm2], _fo[half:][pm2],
                               scene_dir_frac / "ply" / f"pruned_gaussians_view{v2:02d}.ply")
                    export_colored_ply(_fm[:half][pm1], _fl[:half][pm1], num_clusters,
                                       scene_dir_frac / "ply" / f"pruned_colored_clusters_view{v1:02d}.ply")
                    export_colored_ply(_fm[half:][pm2], _fl[half:][pm2], num_clusters,
                                       scene_dir_frac / "ply" / f"pruned_colored_clusters_view{v2:02d}.ply")
                    # Black = kept, green = pruned
                    export_pruning_mask_ply(_fm[:half], pm1,
                                            scene_dir_frac / "ply" / f"mask_black_red_view{v1:02d}.ply")
                    export_pruning_mask_ply(_fm[half:], pm2,
                                            scene_dir_frac / "ply" / f"mask_black_red_view{v2:02d}.ply")
                    # Jet-heatmap coloring — kept Gaussians only
                    export_heatmap_ply(_fm[:half][pm1], _fg[:half][pm1],
                                       scene_dir_frac / "ply" / f"pruned_heatmap_view{v1:02d}.ply")
                    export_heatmap_ply(_fm[half:][pm2], _fg[half:][pm2],
                                       scene_dir_frac / "ply" / f"pruned_heatmap_view{v2:02d}.ply")
                    export_log_heatmap_ply(_fm[:half][pm1], _fg[:half][pm1],
                                           scene_dir_frac / "ply" / f"log_heatmap_view{v1:02d}.ply")
                    export_log_heatmap_ply(_fm[half:][pm2], _fg[half:][pm2],
                                           scene_dir_frac / "ply" / f"log_heatmap_view{v2:02d}.ply")
                    for _p in (10, 20, 30, 40, 50):
                        export_redblue_percentile_ply(_fm[:half][pm1], _fg[:half][pm1], _p,
                            scene_dir_frac / "ply" / f"top{_p}_redblue_view{v1:02d}.ply")
                        export_redblue_percentile_ply(_fm[half:][pm2], _fg[half:][pm2], _p,
                            scene_dir_frac / "ply" / f"top{_p}_redblue_view{v2:02d}.ply")
                    export_2shade_ply(_fm[:half][pm1], _fg[:half][pm1],
                                      scene_dir_frac / "ply" / f"2_shade_pruned_heatmap_view{v1:02d}.ply")
                    export_2shade_ply(_fm[half:][pm2], _fg[half:][pm2],
                                      scene_dir_frac / "ply" / f"2_shade_pruned_heatmap_view{v2:02d}.ply")
                    ply_all_keep_masks[frac].append(torch.cat([pm1, pm2], dim=0))

            end = time.time()
            self.timer.append(end - start)

        # Full PLY (fraction-independent) — save to scene_dir_0.
        if self.test_cfg.save_ply:
            all_means = torch.cat(ply_all_means, dim=0)
            all_labels = torch.cat(ply_all_labels, dim=0)
            all_gradnorms = torch.cat(ply_all_gradnorms, dim=0)
            export_ply(all_means, torch.cat(ply_all_scales, dim=0),
                       torch.cat(ply_all_rotations, dim=0), torch.cat(ply_all_harmonics, dim=0),
                       torch.cat(ply_all_opacities, dim=0), scene_dir_0 / "ply" / "full_gaussians.ply")
            # ── REBUTTAL_SIGGRAPH: also drop the full Gaussian splat here ──
            export_ply(all_means, torch.cat(ply_all_scales, dim=0),
                       torch.cat(ply_all_rotations, dim=0), torch.cat(ply_all_harmonics, dim=0),
                       torch.cat(ply_all_opacities, dim=0), rebuttal_dir / "ply" / "full_gaussians.ply")
            export_colored_ply(all_means, all_labels, num_clusters,
                               scene_dir_0 / "ply" / "full_colored_clusters.ply")
            export_heatmap_ply(all_means, all_gradnorms,
                               scene_dir_0 / "ply" / "full_heatmap.ply")
            export_log_heatmap_ply(all_means, all_gradnorms,
                                   scene_dir_0 / "ply" / "log_heatmap.ply")
            for _p in (10, 20, 30, 40, 50):
                export_redblue_percentile_ply(all_means, all_gradnorms, _p,
                                              scene_dir_0 / "ply" / f"top{_p}_redblue.ply")
            export_2shade_ply(all_means, all_gradnorms,
                              scene_dir_0 / "ply" / "2_shade_full_heatmap.ply")
            # Combined mask + heatmap PLYs per fraction.
            for frac in fractions_to_prune:
                if ply_all_keep_masks[frac]:
                    all_keep = torch.cat(ply_all_keep_masks[frac], dim=0)
                    frac_scene_dir = self._scene_output_dir(scene, frac)
                    export_pruning_mask_ply(all_means, all_keep,
                                            frac_scene_dir / "ply" / "mask_black_red.ply")
                    export_heatmap_ply(all_means[all_keep], all_gradnorms[all_keep],
                                       frac_scene_dir / "ply" / "pruned_heatmap.ply")
                    export_log_heatmap_ply(all_means[all_keep], all_gradnorms[all_keep],
                                           frac_scene_dir / "ply" / "log_heatmap.ply")
                    for _p in (10, 20, 30, 40, 50):
                        export_redblue_percentile_ply(all_means[all_keep], all_gradnorms[all_keep], _p,
                                                      frac_scene_dir / "ply" / f"top{_p}_redblue.ply")
                    export_2shade_ply(all_means[all_keep], all_gradnorms[all_keep],
                                      frac_scene_dir / "ply" / "2_shade_pruned_heatmap.ply")

        # Pre-compute trajectory cameras once (shared across fractions).
        ctx_ext = batch["context"]["extrinsics"][0]   # [V, 4, 4]
        ctx_int = batch["context"]["intrinsics"][0]   # [V, 3, 3]
        near_traj = batch["context"]["near"][:1, 0]   # [1]
        far_traj  = batch["context"]["far"][:1, 0]    # [1]
        num_traj_frames = 150                          # 5 s × 30 fps
        t_raw = torch.linspace(0, 1, num_traj_frames, device=self.device)
        delta = (ctx_ext[0, :3, 3] - ctx_ext[1, :3, 3]).norm()

        if self.test_cfg.save_video:
            # Arc: fast wobble (4 rotations) over a wide interpolation stretch
            tf_arc = generate_wobble_transformation(delta * 0.6, t_raw, num_rotations=4,
                                                    scale_radius_with_t=False)
            ext_arc = interpolate_extrinsics(ctx_ext[0], ctx_ext[1], t_raw * 3 - 1)
            int_arc = interpolate_intrinsics(ctx_int[0], ctx_int[1], t_raw * 3 - 1)
            ext_arc_t = (ext_arc @ tf_arc)[None]                                    # [1,T,4,4]
            int_arc_t = int_arc[None]                                               # [1,T,3,3]

            # Crane: fast vertical oscillation (2 full cycles in 5 s)
            crane_d = delta * 1.0
            tf_crane = torch.eye(4, device=self.device, dtype=torch.float32) \
                           .unsqueeze(0).expand(num_traj_frames, -1, -1).clone()
            tf_crane[:, 1, 3] = crane_d * torch.sin(4 * torch.pi * t_raw)
            ext_crane_t = (rearrange(ctx_ext[0], "i j -> () i j") @ tf_crane)[None]
            int_crane_t = repeat(ctx_int[0], "i j -> b v i j", b=1, v=num_traj_frames)

            # Spiral: 4 tight loops that start large and corckscrew deep into scene
            spiral_r = delta * 1.5 * (1 - t_raw)   # radius shrinks from 1.5× to 0
            spiral_d = delta * 2.5 * t_raw           # deep forward plunge
            tf_spiral = torch.eye(4, device=self.device, dtype=torch.float32) \
                            .unsqueeze(0).expand(num_traj_frames, -1, -1).clone()
            tf_spiral[:, 0, 3] = torch.sin(2 * torch.pi * 4 * t_raw) * spiral_r
            tf_spiral[:, 1, 3] = -torch.cos(2 * torch.pi * 4 * t_raw) * spiral_r
            tf_spiral[:, 2, 3] = spiral_d
            ext_spiral_t = (rearrange(ctx_ext[0], "i j -> () i j") @ tf_spiral)[None]
            int_spiral_t = repeat(ctx_int[0], "i j -> b v i j", b=1, v=num_traj_frames)

            # Figure-8: Lissajous 2:1 in XY (horizontal does 2 cycles, vertical 1)
            # combined with a full zoom in-out — traces a figure-8 path while pulsing
            tf_fig8 = torch.eye(4, device=self.device, dtype=torch.float32) \
                          .unsqueeze(0).expand(num_traj_frames, -1, -1).clone()
            tf_fig8[:, 0, 3] = delta * 2.5 * torch.sin(4 * torch.pi * t_raw)   # 2 Hz horiz
            tf_fig8[:, 1, 3] = delta * 1.2 * torch.sin(2 * torch.pi * t_raw)   # 1 Hz vert
            tf_fig8[:, 2, 3] = delta * 2.0 * torch.sin(2 * torch.pi * t_raw)   # 1 Hz zoom
            ext_fig8_t = (rearrange(ctx_ext[0], "i j -> () i j") @ tf_fig8)[None]
            int_fig8_t = repeat(ctx_int[0], "i j -> b v i j", b=1, v=num_traj_frames)

            # Helix dive: 5 corkscrew loops with aggressive forward translation
            helix_r = delta * 1.8
            helix_d = delta * 3.0
            tf_helix = torch.eye(4, device=self.device, dtype=torch.float32) \
                           .unsqueeze(0).expand(num_traj_frames, -1, -1).clone()
            tf_helix[:, 0, 3] = helix_r * torch.sin(2 * torch.pi * 5 * t_raw)
            tf_helix[:, 1, 3] = helix_r * (torch.cos(2 * torch.pi * 5 * t_raw) - 1)
            tf_helix[:, 2, 3] = helix_d * t_raw
            ext_helix_t = (rearrange(ctx_ext[0], "i j -> () i j") @ tf_helix)[None]
            int_helix_t = repeat(ctx_int[0], "i j -> b v i j", b=1, v=num_traj_frames)

            # Whiplash: 5-Hz X vs 3-Hz Y vs 2-Hz Z — coprime frequencies create
            # a dense Lissajous knot with no repeated frame across the 5 s clip
            tf_whip = torch.eye(4, device=self.device, dtype=torch.float32) \
                          .unsqueeze(0).expand(num_traj_frames, -1, -1).clone()
            tf_whip[:, 0, 3] = delta * 2.0 * torch.sin(2 * torch.pi * 5 * t_raw)
            tf_whip[:, 1, 3] = delta * 1.5 * torch.sin(2 * torch.pi * 3 * t_raw)
            tf_whip[:, 2, 3] = delta * 2.5 * torch.sin(2 * torch.pi * 2 * t_raw)
            ext_whip_t = (rearrange(ctx_ext[0], "i j -> () i j") @ tf_whip)[None]
            int_whip_t = repeat(ctx_int[0], "i j -> b v i j", b=1, v=num_traj_frames)

            # Grand tour: wide interp sweep (4× stretch) + simultaneous crane + dolly
            # — covers far beyond both context views while adding vertical + depth motion
            t_grand = t_raw * 4 - 1.5   # stretch interp well past [0,1]
            ext_grand_base = interpolate_extrinsics(ctx_ext[0], ctx_ext[1], t_grand)
            int_grand_base = interpolate_intrinsics(ctx_int[0], ctx_int[1], t_grand)
            tf_grand = torch.eye(4, device=self.device, dtype=torch.float32) \
                           .unsqueeze(0).expand(num_traj_frames, -1, -1).clone()
            tf_grand[:, 1, 3] = delta * 1.5 * torch.sin(3 * torch.pi * t_raw)   # 1.5 crane cycles
            tf_grand[:, 2, 3] = delta * 2.0 * torch.sin(2 * torch.pi * t_raw)   # 1 zoom cycle
            ext_grand_t = (ext_grand_base @ tf_grand)[None]
            int_grand_t = int_grand_base[None]

        rgb_gt = batch["target"]["image"][0]

        # Per-fraction: decode, save renders, videos, metrics.
        for frac in fractions_to_prune:
            scene_dir_frac = self._scene_output_dir(scene, frac)
            print(f"  [8/8] Decode + save  prune={frac:.2f} ...")

            gaussians_2_frac = concat_gaussians(gaussians_per_frac[frac])
            _rend_t0 = self._t_begin()
            output = self.decoder.forward(
                gaussians_2_frac,
                batch["target"]["extrinsics"],
                batch["target"]["intrinsics"],
                batch["target"]["near"],
                batch["target"]["far"],
                (h, w),
                depth_mode=self.train_cfg.depth_mode,
            )
            self._t_end_multi(_rend_t0, "_test_compute_accum")
            rgb_pred = output.color[0]

            if not _timing_nosave:
                print(f"        Saving {len(rgb_pred)} target renders ...")
                for v_idx, color in enumerate(rgb_pred):
                    save_image(color, str(scene_dir_frac / "rendered" / f"target_{v_idx:06d}.png"))

                # ── REBUTTAL_SIGGRAPH: save target GT + rendered target (primary fraction only) ──
                if frac == fractions_to_prune[0]:
                    for v_idx, color in enumerate(rgb_pred):
                        save_image(color, str(rebuttal_dir / "target_rendered" / f"target_{v_idx:06d}.png"))
                    for index, gt in zip(batch["target"]["index"][0], rgb_gt):
                        save_image(gt, str(rebuttal_dir / "target_gt" / f"{index:0>6}.png"))

            if self.test_cfg.save_image:
                for index, gt in zip(batch["target"]["index"][0], rgb_gt):
                    save_image(gt, str(scene_dir_frac / "gt" / f"{index:0>6}.png"))

            if self.test_cfg.save_video:
                frame_str = "_".join([str(x.item()) for x in batch["context"]["index"][0]])
                save_video([a for a in rgb_pred],
                           str(scene_dir_frac / "videos" / f"{scene}_frame_{frame_str}.mp4"))
                print(f"        Saving trajectory videos (7 trajectories) ...")
                for traj_name, ext_t, int_t in [
                    ("arc",       ext_arc_t,    int_arc_t),
                    ("crane",     ext_crane_t,  int_crane_t),
                    ("spiral",    ext_spiral_t, int_spiral_t),
                    ("figure8",   ext_fig8_t,   int_fig8_t),
                    ("helix",     ext_helix_t,  int_helix_t),
                    ("whiplash",  ext_whip_t,   int_whip_t),
                    ("grandtour", ext_grand_t,  int_grand_t),
                ]:
                    self._render_and_save_trajectory_video(
                        gaussians_2_frac, ext_t, int_t, near_traj, far_traj, (h, w),
                        scene_dir_frac / "videos" / f"{scene}_{traj_name}.mp4",
                    )

            if self.test_cfg.save_compare:
                comparison = hcat(
                    add_label(vcat(*inverse_normalize(batch["context"]["image"][0])), "Context"),
                    add_label(vcat(*rgb_gt), "Target (Ground Truth)"),
                    add_label(vcat(*rgb_pred), "Target (Prediction)"),
                )
                save_image(comparison, str(scene_dir_frac / "compare.png"))

            if self.test_cfg.compute_scores:
                overlap = batch["context"]["overlap"][0]
                overlap_tag = get_overlap_tag(overlap)
                all_metrics = {
                    "lpips_ours": float(compute_lpips(rgb_gt, rgb_pred).mean()),
                    "ssim_ours": float(compute_ssim(rgb_gt, rgb_pred).mean()),
                    "psnr_ours": float(compute_psnr(rgb_gt, rgb_pred).mean()),
                }
                self.log_dict(all_metrics)
                self.print_preview_metrics(all_metrics, ["ours"], overlap_tag=overlap_tag)
                scene_metrics = {**all_metrics, "scene": scene, "overlap_tag": overlap_tag}
                frac_key = f"prune_{frac:.2f}"
                if frac_key not in self._scene_metrics:
                    self._scene_metrics[frac_key] = []
                self._scene_metrics[frac_key].append(scene_metrics)
                metrics_file = scene_dir_frac / "metrics" / "metrics.json"
                metrics_file.parent.mkdir(parents=True, exist_ok=True)
                with open(metrics_file, "w") as f:
                    json.dump(scene_metrics, f, indent=2)

        print(f"  Scene {scene} done. Fractions: {fractions_to_prune}")

        # Profiling: record this scene's (model-compute total, overhead) and flush.
        # "total" is the summed model compute (encoder + RSS + KMeans + mask + render),
        # deliberately EXCLUDING all disk saving / metric computation.
        if self._timing_enabled:
            total_time = self._test_compute_accum
            self._test_timing_records.append((total_time, self._test_overhead_accum))
            self._flush_timing(
                self._test_timing_records,
                os.environ.get("SENSITIVE_TIMING_TEST_FILE", "timing_test.txt"),
                "EVALUATION (model compute only, per scene)",
            )
            ratio = self._test_overhead_accum / total_time if total_time > 0 else float("nan")
            print(
                f"[timing] eval iter {len(self._test_timing_records)}: "
                f"model_compute={total_time:.4f}s  grad->mask overhead={self._test_overhead_accum:.4f}s  "
                f"ratio={ratio:.4f}"
            )

        # Advance scene counter; stop trainer if limit reached.
        self._n_scenes_done = n_done + 1
        if self.test_cfg.max_scenes > 0 and self._n_scenes_done >= self.test_cfg.max_scenes:
            print(f"Reached max_scenes={self.test_cfg.max_scenes}. Stopping.")
            self.trainer.should_stop = True

    def test_step_align(self, batch, gaussians):
        self.encoder.eval()
        for param in self.encoder.parameters():
            param.requires_grad = False

        b, v, _, h, w = batch["target"]["image"].shape
        with torch.set_grad_enabled(True):
            cam_rot_delta = nn.Parameter(
                torch.zeros([b, v, 3], requires_grad=True, device=self.device)
            )
            cam_trans_delta = nn.Parameter(
                torch.zeros([b, v, 3], requires_grad=True, device=self.device)
            )
            pose_optimizer = torch.optim.Adam(
                [
                    {"params": [cam_rot_delta], "lr": self.test_cfg.rot_opt_lr},
                    {"params": [cam_trans_delta], "lr": self.test_cfg.trans_opt_lr},
                ]
            )
            extrinsics = batch["target"]["extrinsics"].clone()
            with self.benchmarker.time("optimize"):
                for _ in range(self.test_cfg.pose_align_steps):
                    pose_optimizer.zero_grad()
                    output = self.decoder.forward(
                        gaussians,
                        extrinsics,
                        batch["target"]["intrinsics"],
                        batch["target"]["near"],
                        batch["target"]["far"],
                        (h, w),
                        cam_rot_delta=cam_rot_delta,
                        cam_trans_delta=cam_trans_delta,
                    )
                    total_loss = sum(
                        loss_fn.forward(output, batch, gaussians, self.global_step)
                        for loss_fn in self.losses
                    )
                    total_loss.backward()
                    with torch.no_grad():
                        pose_optimizer.step()
                        new_extrinsic = update_pose(
                            cam_rot_delta=rearrange(cam_rot_delta, "b v i -> (b v) i"),
                            cam_trans_delta=rearrange(cam_trans_delta, "b v i -> (b v) i"),
                            extrinsics=rearrange(extrinsics, "b v i j -> (b v) i j"),
                        )
                        cam_rot_delta.data.fill_(0)
                        cam_trans_delta.data.fill_(0)
                        extrinsics = rearrange(new_extrinsic, "(b v) i j -> b v i j", b=b, v=v)

        return self.decoder.forward(
            gaussians,
            extrinsics,
            batch["target"]["intrinsics"],
            batch["target"]["near"],
            batch["target"]["far"],
            (h, w),
        )

    def on_test_end(self) -> None:
        name = get_cfg()["wandb"]["name"]
        self.benchmarker.dump(self.test_cfg.output_path / name / "benchmark.json")
        self.benchmarker.dump_memory(self.test_cfg.output_path / name / "peak_memory.json")
        self.benchmarker.summarize()

        # Save aggregated metrics — one summary per pruning fraction.
        dataset_name = self.test_cfg.dataset_name or "output"
        for frac_key, metrics_list in self._scene_metrics.items():
            summary_dir = self.test_cfg.output_path / dataset_name / frac_key
            summary_dir.mkdir(parents=True, exist_ok=True)
            metric_keys = [k for k in metrics_list[0] if k not in ("scene", "overlap_tag")]
            aggregated: dict = {k: sum(m[k] for m in metrics_list) / len(metrics_list)
                                for k in metric_keys}
            aggregated["n_scenes"] = len(metrics_list)

            with open(summary_dir / "metrics_summary.json", "w") as f:
                json.dump(aggregated, f, indent=2)
            csv_path = summary_dir / "metrics_summary.csv"
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(aggregated.keys()))
                writer.writeheader()
                writer.writerow(aggregated)

            print(f"\n[{frac_key}] Aggregated metrics ({len(metrics_list)} scenes):")
            for k, v in aggregated.items():
                if k != "n_scenes":
                    print(f"  {k}: {v:.4f}")
            print(f"  Saved to: {summary_dir}")

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @rank_zero_only
    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        # Validation is currently disabled.
        return

    # ------------------------------------------------------------------
    # Trajectory video helpers (used in test_step, saved to disk)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _render_and_save_trajectory_video(
        self,
        gaussians,
        extrinsics_traj: Float[Tensor, "b t 4 4"],
        intrinsics_traj: Float[Tensor, "b t 3 3"],
        near: Float[Tensor, " b"],
        far: Float[Tensor, " b"],
        image_size: tuple,
        output_path: Path,
        fps: int = 30,
    ) -> None:
        T = extrinsics_traj.shape[1]
        near_v = repeat(near, "b -> b v", v=T)
        far_v = repeat(far, "b -> b v", v=T)
        out = self.decoder.forward(
            gaussians, extrinsics_traj, intrinsics_traj, near_v, far_v, image_size
        )
        frames = [out.color[0, i] for i in range(T)]
        save_video(frames, str(output_path), fps=fps)

    # ------------------------------------------------------------------
    # Video rendering (used during extended validation)
    # ------------------------------------------------------------------

    @rank_zero_only
    def render_video_wobble(self, batch: BatchedExample) -> None:
        _, v, _, _ = batch["context"]["extrinsics"].shape
        if v != 2:
            return

        def trajectory_fn(t):
            origin_a = batch["context"]["extrinsics"][:, 0, :3, 3]
            origin_b = batch["context"]["extrinsics"][:, 1, :3, 3]
            delta = (origin_a - origin_b).norm(dim=-1)
            extrinsics = generate_wobble(batch["context"]["extrinsics"][:, 0], delta * 0.25, t)
            intrinsics = repeat(
                batch["context"]["intrinsics"][:, 0], "b i j -> b v i j", v=t.shape[0]
            )
            return extrinsics, intrinsics

        return self.render_video_generic(batch, trajectory_fn, "wobble", num_frames=60)

    @rank_zero_only
    def render_video_interpolation(self, batch: BatchedExample) -> None:
        _, v, _, _ = batch["context"]["extrinsics"].shape

        def trajectory_fn(t):
            extrinsics = interpolate_extrinsics(
                batch["context"]["extrinsics"][0, 0],
                batch["context"]["extrinsics"][0, 1] if v == 2 else batch["target"]["extrinsics"][0, 0],
                t,
            )
            intrinsics = interpolate_intrinsics(
                batch["context"]["intrinsics"][0, 0],
                batch["context"]["intrinsics"][0, 1] if v == 2 else batch["target"]["intrinsics"][0, 0],
                t,
            )
            return extrinsics[None], intrinsics[None]

        return self.render_video_generic(batch, trajectory_fn, "rgb")

    @rank_zero_only
    def render_video_interpolation_exaggerated(self, batch: BatchedExample) -> None:
        _, v, _, _ = batch["context"]["extrinsics"].shape
        if v != 2:
            return

        def trajectory_fn(t):
            origin_a = batch["context"]["extrinsics"][:, 0, :3, 3]
            origin_b = batch["context"]["extrinsics"][:, 1, :3, 3]
            delta = (origin_a - origin_b).norm(dim=-1)
            tf = generate_wobble_transformation(delta * 0.5, t, 5, scale_radius_with_t=False)
            extrinsics = interpolate_extrinsics(
                batch["context"]["extrinsics"][0, 0],
                batch["context"]["extrinsics"][0, 1] if v == 2 else batch["target"]["extrinsics"][0, 0],
                t * 5 - 2,
            )
            intrinsics = interpolate_intrinsics(
                batch["context"]["intrinsics"][0, 0],
                batch["context"]["intrinsics"][0, 1] if v == 2 else batch["target"]["intrinsics"][0, 0],
                t * 5 - 2,
            )
            return extrinsics @ tf, intrinsics[None]

        return self.render_video_generic(
            batch, trajectory_fn, "interpolation_exaggerated",
            num_frames=300, smooth=False, loop_reverse=False,
        )

    @rank_zero_only
    def render_video_generic(
        self,
        batch: BatchedExample,
        trajectory_fn: TrajectoryFn,
        name: str,
        num_frames: int = 30,
        smooth: bool = True,
        loop_reverse: bool = True,
    ) -> None:
        gaussians = self.encoder(batch["context"], self.global_step)

        t = torch.linspace(0, 1, num_frames, dtype=torch.float32, device=self.device)
        if smooth:
            t = (torch.cos(torch.pi * (t + 1)) + 1) / 2

        extrinsics, intrinsics = trajectory_fn(t)
        _, _, _, h, w = batch["context"]["image"].shape
        near = repeat(batch["context"]["near"][:, 0], "b -> b v", v=num_frames)
        far = repeat(batch["context"]["far"][:, 0], "b -> b v", v=num_frames)
        output = self.decoder.forward(gaussians, extrinsics, intrinsics, near, far, (h, w), "depth")

        images = [
            vcat(rgb, depth)
            for rgb, depth in zip(output.color[0], vis_depth_map(output.depth[0]))
        ]
        video = torch.stack(images)
        video = (video.clip(min=0, max=1) * 255).type(torch.uint8).cpu().numpy()
        if loop_reverse:
            video = pack([video, video[::-1][1:-1]], "* c h w")[0]
        visualizations = {f"video/{name}": wandb.Video(video[None], fps=30, format="mp4")}

        try:
            wandb.log(visualizations)
        except Exception:
            assert isinstance(self.logger, LocalLogger)
            for key, value in visualizations.items():
                tensor = value._prepare_video(value.data)
                clip = mpy.ImageSequenceClip(list(tensor), fps=20)
                dir = LOG_PATH / key
                dir.mkdir(exist_ok=True, parents=True)
                clip.write_videofile(str(dir / f"{self.global_step:0>6}.mp4"), logger=None)

    # ------------------------------------------------------------------
    # Metrics printing
    # ------------------------------------------------------------------

    def print_preview_metrics(
        self,
        metrics: dict[str, float | Tensor],
        methods: list[str] | None = None,
        overlap_tag: str | None = None,
    ) -> None:
        if getattr(self, "running_metrics", None) is None:
            self.running_metrics = dict(metrics)
            self.running_metric_steps = 1
        else:
            s = self.running_metric_steps
            self.running_metrics = {
                k: ((s * v) + metrics[k]) / (s + 1) for k, v in self.running_metrics.items()
            }
            self.running_metric_steps += 1

        if overlap_tag is not None:
            if getattr(self, "running_metrics_sub", None) is None:
                self.running_metrics_sub = {overlap_tag: dict(metrics)}
                self.running_metric_steps_sub = {overlap_tag: 1}
            elif overlap_tag not in self.running_metrics_sub:
                self.running_metrics_sub[overlap_tag] = dict(metrics)
                self.running_metric_steps_sub[overlap_tag] = 1
            else:
                s = self.running_metric_steps_sub[overlap_tag]
                self.running_metrics_sub[overlap_tag] = {
                    k: ((s * v) + metrics[k]) / (s + 1)
                    for k, v in self.running_metrics_sub[overlap_tag].items()
                }
                self.running_metric_steps_sub[overlap_tag] += 1

        metric_list = ["psnr", "lpips", "ssim"]

        def _print_table(running_metric, methods=None):
            methods = methods or ["ours"]
            table = [
                (method, *[f"{running_metric[f'{m}_{method}']:.3f}" for m in metric_list])
                for method in methods
            ]
            print(tabulate(table, headers=["Method"] + metric_list))

        print("All Pairs:")
        _print_table(self.running_metrics, methods)
        if overlap_tag is not None:
            for k, v in self.running_metrics_sub.items():
                print(f"Overlap: {k}")
                _print_table(v, methods)

    # ------------------------------------------------------------------
    # Optimiser
    # ------------------------------------------------------------------

    def configure_optimizers(self):
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError(
                "No trainable parameters found. Check that the encoder's "
                "delta_gaussian_param_head is not frozen."
            )

        optimizer = torch.optim.AdamW(
            [{"params": trainable_params, "lr": self.optimizer_cfg.lr}],
            lr=self.optimizer_cfg.lr,
            weight_decay=0.05,
            betas=(0.9, 0.95),
        )

        warm_up_steps = self.optimizer_cfg.warm_up_steps
        warm_up = torch.optim.lr_scheduler.LinearLR(
            optimizer, 1 / warm_up_steps, 1, total_iters=warm_up_steps
        )
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=get_cfg()["trainer"]["max_steps"],
            eta_min=self.optimizer_cfg.lr * 0.1,
        )
        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warm_up, lr_scheduler], milestones=[warm_up_steps]
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": lr_scheduler, "interval": "step", "frequency": 1},
        }
