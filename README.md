<h1 align="center">SensitiveSplat: Feed-Forward Controllable 3D Gaussian Splatting via Rendering Sensitivity and Self-Distillation</h1>

<p align="center"><b>AAAI 2027</b></p>

<p align="center">
  <a href="https://badrinaths.github.io/SensitiveSplat/">Project Page</a>
  &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2612.21270">Paper</a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/srihar2k3/sensitive-splat">Models</a>
</p>

Feed-forward 3D Gaussian reconstruction has shown remarkable success by enabling rapid scene
reconstruction through the direct prediction of a fixed number of Gaussian primitives. Yet the
resulting representations scale with the number of input views rather than the underlying scene
complexity, producing redundant Gaussians in dense-view settings and unnecessarily increasing
memory, storage, and rendering costs. Existing approaches mitigate this through post hoc pruning,
but require costly per-scene optimization or rely on heuristic importance measures that fail to
capture each Gaussian's true contribution to rendering. We introduce SensitiveSplat, a controllable
feed-forward 3D Gaussian framework that enables continuous adjustment of the primitive budget
without per-scene optimization. Our key contribution is a Rendering Sensitivity Score (RSS), a
rendering-aware importance measure that identifies low-contributing Gaussians for principled
pruning, while a self-distillation strategy preserves geometric and visual fidelity in the compact
representation. Across multiple datasets and pruning levels, SensitiveSplat achieves
state-of-the-art reconstruction quality, outperforming prior methods by up to 3 dB PSNR while
delivering a 2.4× rendering speedup. Moreover, RSS serves as a general-purpose ranking signal that
improves existing feed-forward backbones without retraining.

---

## 1. Setup

The environment is the same as [NoPoSplat](https://github.com/cvg/NoPoSplat) (Python 3.10,
PyTorch 2.1.2 + CUDA 11.8, the custom rasterizer, and the CroCo RoPE CUDA kernels). Follow
NoPoSplat's setup, then install this repo's requirements:

```bash
pip install -r requirements.txt
```

## 2. Data

The pipeline evaluates on RealEstate10K (RE10K) and ACID. Download/prepare each dataset into the
chunked format used by the loader, then point the config at it.

- Evaluation index files are provided in [`assets/`](assets/)
  (`evaluation_index_re10k.json`, `evaluation_index_acid.json`).

Any path marked **`# FILL HERE`** in the scripts/configs must be set to your local location
before running (dataset root, checkpoint, etc.).

## 3. Checkpoints

Trained models are on Hugging Face: https://huggingface.co/srihar2k3/sensitive-splat

- `re10k.ckpt` — RealEstate10K
- `acid.ckpt` — ACID

Download them and point the checkpoint path to the file (`CKPT` in the run scripts, or
`checkpointing.load=` on the command line).

```bash
pip install -U huggingface_hub
hf download srihar2k3/sensitive-splat re10k.ckpt --local-dir checkpoints
hf download srihar2k3/sensitive-splat acid.ckpt  --local-dir checkpoints
```

## 4. Evaluation

The runner evaluates a full pruning sweep (0% → 70%) in a **single model load**: the encoder,
RSS and K-means run once per scene, and only the mask is rebuilt per fraction.

```bash
# Edit the CONFIGURATION block (fill in CKPT and DATASET_ROOT), then:
bash run_re10k.sh      # RealEstate10K
bash run_acid.sh       # ACID
bash run_all.sh        # both, one per GPU (add --sequential to run on a single GPU)
```

Options are set in the CONFIGURATION block at the top of each script.

## 5. Training

```bash
# Base novel-view-synthesis training
python -m src.main +experiment=re10k

# Sensitivity-aware fine-tuning (delta head + self-distillation)
python -m src.main +experiment=sensitive_re10k \
    model.encoder.pretrained_weights=/path/to/base_weights.ckpt \
    dataset.re10k.roots=[/path/to/re10k]
```

## 6. Repository layout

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

This project is built on top of [NoPoSplat](https://github.com/cvg/NoPoSplat), and reuses
components from [DUSt3R / CroCo](https://github.com/naver/dust3r),
[MASt3R](https://github.com/naver/mast3r), and
[diff-gaussian-rasterization-w-pose](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose).
We thank the authors for releasing their code.

## License

Released under the MIT License. Third-party components retain their original licenses
(see the headers in the corresponding source files).
