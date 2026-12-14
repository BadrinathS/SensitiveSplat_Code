#!/bin/bash
# RE10K pruning sweep: 0% -> 70% in 10% steps. Edit config below, then run.

set -euo pipefail

# ---- config ----

GPU=2
CKPT="/path/to/re10k.ckpt"        # FILL HERE  (download: huggingface.co/srihar2k3/sensitive-splat)
EVAL_INDEX="$(pwd)/assets/evaluation_index_re10k.json"
DATASET_ROOT="/path/to/re10k"                # FILL HERE
OUTPUT_DIR="$(pwd)/outputs/test"

# Scenes to evaluate — space-separated, comma-joined automatically. Leave empty ("") for all scenes.
SCENES="0f7e8bf1137abcac 0a9f2831a3e73de8 0a6680fe6e8e09d7 0ab14ffa7e541b0b 0e00a382b62667c0 0ef15055b44649e3 0f61837b9749da34 0fb6678e63316201 1ca4db19711258a0 1f7770ac5cbb41eb 2b4f6fdcabf53d59 2cf1a544b179b1a7 2f4bcd593fe37158 ff58ffaac40eb035 f1c659ac9ea21f4f f064b09eb6a34ef7"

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

echo "RE10K  |  scenes: ${SCENE_FILTER}"
echo "Sweep : ${PRUNE_LIST}  (single model load)"
echo "Output: ${OUTPUT_DIR}/realestate10k/"
echo "============================================================"

CUDA_VISIBLE_DEVICES=${GPU} python -m src.main \
    +experiment=re10k \
    mode=test \
    checkpointing.load=${CKPT} \
    dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
    dataset.re10k.view_sampler.index_path=${EVAL_INDEX} \
    dataset.re10k.roots=[${DATASET_ROOT}] \
    test.output_path=${OUTPUT_DIR} \
    test.dataset_name=realestate10k \
    "test.fractions_to_prune=${PRUNE_LIST}" \
    "test.scene_filter='${SCENE_FILTER}'" \
    test.max_scenes=${MAX_SCENES} \
    test.save_image=${SAVE_IMAGE} \
    test.save_video=${SAVE_VIDEO} \
    test.save_compare=${SAVE_COMPARE} \
    test.save_pointmaps=${SAVE_POINTMAPS} \
    test.save_ply=${SAVE_PLY} \
    test.compute_scores=${COMPUTE_SCORES} \
    wandb.name=re10k_sweep

echo ""
echo "============================================================"
echo "RE10K sweep done. Outputs in: ${OUTPUT_DIR}/realestate10k/"
# Metrics (PSNR/SSIM/LPIPS) per fraction: outputs/test/{dataset_name}/prune_{frac}/metrics_summary.{json,csv}
