#!/bin/bash
# ACID pruning sweep: 0% -> 70% in 10% steps. Edit config below, then run.

set -euo pipefail

# ---- config ----

GPU=1
CKPT="/path/to/acid.ckpt"         # FILL HERE  (download: huggingface.co/srihar2k3/sensitive-splat)
EVAL_INDEX="$(pwd)/assets/evaluation_index_acid.json"
DATASET_ROOT="/path/to/acid"                 # FILL HERE
OUTPUT_DIR="$(pwd)/outputs/test"

# Scenes to evaluate — space-separated, comma-joined automatically. Leave empty ("") for all scenes.
SCENES="0b6accf51460a0b1 1c0cf7bd20565135 1f5ba6f390f7d040 3c2a75372fe6f072 5ed91f2069b6235a 6b583722bbdf4c0b 6d90c54ca6238553 7ad139af09ddd79a 7c9494fd4f106d9c 8d3989a5152c685b 20a2b54bb845c6e8 9b9d21d5d9b37b5d 9d135df6deed8d75 00eb680b51e30523"

# Pruning fractions — all evaluated in a single model load
PRUNE_LIST="[0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7]"

# How many scenes: -1 = full benchmark, or set a number for a quick subset
MAX_SCENES=-1

# output flags
SAVE_IMAGE=true
SAVE_VIDEO=true
SAVE_COMPARE=true
SAVE_POINTMAPS=true    # slow; set false for metrics-only runs
SAVE_PLY=true
COMPUTE_SCORES=true

# run
SCENE_FILTER="$(echo $SCENES | tr ' ' ',')"

echo "ACID   |  scenes: ${SCENE_FILTER}"
echo "Sweep : ${PRUNE_LIST}  (single model load)"
echo "Output: ${OUTPUT_DIR}/acid/"
echo "============================================================"

CUDA_VISIBLE_DEVICES=${GPU} python -m src.main \
    +experiment=acid \
    mode=test \
    checkpointing.load=${CKPT} \
    dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
    dataset.re10k.view_sampler.index_path=${EVAL_INDEX} \
    dataset.re10k.roots=[${DATASET_ROOT}] \
    test.output_path=${OUTPUT_DIR} \
    test.dataset_name=acid \
    "test.fractions_to_prune=${PRUNE_LIST}" \
    "test.scene_filter='${SCENE_FILTER}'" \
    test.max_scenes=${MAX_SCENES} \
    test.save_image=${SAVE_IMAGE} \
    test.save_video=${SAVE_VIDEO} \
    test.save_compare=${SAVE_COMPARE} \
    test.save_pointmaps=${SAVE_POINTMAPS} \
    test.save_ply=${SAVE_PLY} \
    test.compute_scores=${COMPUTE_SCORES} \
    wandb.name=acid_sweep

echo ""
echo "============================================================"
echo "ACID sweep done. Outputs in: ${OUTPUT_DIR}/acid/"
# Metrics (PSNR/SSIM/LPIPS) per fraction: outputs/test/{dataset_name}/prune_{frac}/metrics_summary.{json,csv}
