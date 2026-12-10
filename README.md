# SensitiveSplat

**Feed-Forward Controllable 3D Gaussian Splatting via Rendering Sensitivity and Self-Distillation**

SensitiveSplat is a pose-free, feed-forward novel-view-synthesis method built on Gaussian
Splatting. Given a few context images (no camera poses), an encoder predicts one 3D Gaussian
per pixel. A **Rendering Sensitivity Score (RSS)** — a reference-free, optimization-free measure
of how much each Gaussian influences the rendered image, obtained from a single backward pass
through the renderer — then drives a structured, budget-aware pruning of the Gaussians. The
retained primitives are re-predicted by a sensitivity-aware decoder and anchored to the
full-budget model through self-distillation, keeping reconstruction quality while rendering
substantially faster.

---

## 1. Setup

Requires Python 3.10, PyTorch 2.1.2 + CUDA 11.8, and a working CUDA toolchain (the rasterizer
and RoPE kernels are compiled from source).

```bash
# 1. environment
conda create -y -n sensitivesplat python=3.10
conda activate sensitivesplat

# 2. PyTorch (CUDA 11.8)
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
    --index-url https://download.pytorch.org/whl/cu118

# 3. dependencies (includes the custom rasterizer diff-gaussian-rasterization-w-pose,
#    built from source)
pip install -r requirements.txt

# 4. compile the RoPE CUDA kernels (CroCo v2)
cd src/model/encoder/backbone/croco/curope/
python setup.py build_ext --inplace
cd -
```

## 2. Data

The pipeline evaluates on RealEstate10K (RE10K) and ACID. Download/prepare each dataset into the
chunked format used by the loader, then point the config at it.

- Evaluation index files are provided in [`assets/`](assets/)
  (`evaluation_index_re10k.json`, `evaluation_index_acid.json`).
- DL3DV can be converted with [`src/scripts/convert_dl3dv.py`](src/scripts/convert_dl3dv.py).

Any path marked **`# FILL HERE`** in the scripts/configs must be set to your local location
before running (dataset root, checkpoint, etc.).

## 3. Evaluation (pruning sweep)

The runner evaluates a full pruning sweep (0% → 70%) in a **single model load**: the encoder,
RSS and K-means run once per scene, and only the mask is rebuilt per fraction.

```bash
# Edit the CONFIGURATION block (fill in CKPT and DATASET_ROOT), then:
bash run_re10k.sh      # RealEstate10K
bash run_acid.sh       # ACID
bash run_all.sh        # both, one per GPU (add --sequential to run on a single GPU)
```

Or call the entry point directly:

```bash
CUDA_VISIBLE_DEVICES=0 python -m src.main \
    +experiment=re10k mode=test \
    checkpointing.load=/path/to/checkpoint.ckpt \
    dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
    dataset.re10k.view_sampler.index_path=assets/evaluation_index_re10k.json \
    dataset.re10k.roots=[/path/to/re10k] \
    test.dataset_name=realestate10k \
    "test.fractions_to_prune=[0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7]" \
    test.max_scenes=-1
```

Notes:
- `test.max_scenes` defaults to `5`; pass `test.max_scenes=-1` for a full-benchmark run.
- `test.fractions_to_prune` is a list; all fractions are evaluated in one model load.
- `test.scene_filter` is a comma-separated list of scene IDs (empty = all scenes).
- `test.save_pointmaps=true` is slow — turn it off for pure metrics runs.

Metrics (PSNR / SSIM / LPIPS) per fraction are written to
`outputs/test/{dataset_name}/prune_{frac}/metrics_summary.{json,csv}`.

## 4. Training

```bash
# Base novel-view-synthesis training
python -m src.main +experiment=re10k

# Sensitivity-aware fine-tuning (delta head + self-distillation)
python -m src.main +experiment=sensitive_re10k \
    model.encoder.pretrained_weights=/path/to/base_weights.ckpt \
    dataset.re10k.roots=[/path/to/re10k]
```

Hydra overrides work anywhere on the command line, e.g.
`trainer.max_steps=100000 optimizer.lr=3e-4`.

## 5. Repository layout

```
src/              core implementation
  main.py           Hydra entry point (train / test)
  model/            encoder, decoder, RSS + pruning, distiller
  loss/             reconstruction + regularization losses
  dataset/          loaders, view samplers, shims
  evaluation/       metrics
  scripts/          data conversion / metric utilities
config/           Hydra configs (experiment / dataset / model / loss)
assets/           evaluation index files
run_*.sh          evaluation and timing runners
```

## Acknowledgements

Built on [NoPoSplat](https://github.com/cvg/NoPoSplat) and the CroCo / DUSt3R / MASt3R line of
work. Please also respect the licenses of those upstream projects.
# SensitiveSplat_Code
