#!/bin/bash
# Evaluation timing: per-scene inference time vs. RSS->KMeans->mask overhead.

set -euo pipefail

# configuration
GPU=1
ITERS=20                      # number of evaluation scenes to time & average
PRUNE_FRAC="[0.0]"           # 0% pruning

CKPT="/path/to/re10k_checkpoint.ckpt"        # FILL HERE
EVAL_INDEX="$(pwd)/assets/evaluation_index_re10k.json"
DATASET_ROOT="/path/to/re10k"                # FILL HERE
OUTPUT_DIR="$(pwd)/outputs/test"
TEST_TIMING_FILE="$(pwd)/timing_test.txt"

# run
echo "EVALUATION timing  |  scenes=${ITERS}  prune=${PRUNE_FRAC}  gpu=${GPU}"
echo "Output timing file: ${TEST_TIMING_FILE}"
echo "============================================================"

CUDA_VISIBLE_DEVICES=${GPU} \
SENSITIVE_TIMING=1 \
SENSITIVE_TIMING_NOSAVE=0 \
LIMIT_TEST_BATCHES=${ITERS} \
SENSITIVE_TIMING_TEST_FILE="${TEST_TIMING_FILE}" \
python -m src.main \
    +experiment=re10k \
    mode=test \
    checkpointing.load=${CKPT} \
    dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
    dataset.re10k.view_sampler.index_path=${EVAL_INDEX} \
    dataset.re10k.view_sampler.num_context_views=2 \
    dataset.re10k.roots=[${DATASET_ROOT}] \
    test.output_path=${OUTPUT_DIR} \
    test.dataset_name=realestate10k \
    "test.fractions_to_prune=${PRUNE_FRAC}" \
    "test.scene_filter=''" \
    test.max_scenes=${ITERS} \
    test.save_image=true \
    test.save_video=false \
    test.save_compare=false \
    test.save_pointmaps=false \
    test.save_ply=true \
    test.compute_scores=true \
    wandb.name=timing_test

echo ""
echo "============================================================"
echo "EVALUATION timing done. Summary written to: ${TEST_TIMING_FILE}"
cat "${TEST_TIMING_FILE}"
