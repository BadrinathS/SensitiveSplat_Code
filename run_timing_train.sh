#!/bin/bash
# Training timing: per-iteration total time vs. RSS->KMeans->mask overhead.

set -euo pipefail

# configuration
GPU=3
ITERS=20                      # number of training iterations to time & average
BATCH=1                       # per-iteration batch size (affects total time)

CKPT="/path/to/re10k_checkpoint.ckpt"        # FILL HERE
DATASET_ROOT="/path/to/re10k"                # FILL HERE
TRAIN_TIMING_FILE="$(pwd)/timing_train.txt"

# run
echo "TRAINING timing  |  iters=${ITERS}  batch=${BATCH}  gpu=${GPU}"
echo "Output timing file: ${TRAIN_TIMING_FILE}"
echo "============================================================"

CUDA_VISIBLE_DEVICES=${GPU} \
SENSITIVE_TIMING=1 \
SENSITIVE_TIMING_TRAIN_FILE="${TRAIN_TIMING_FILE}" \
python -m src.main \
    +experiment=sensitive_re10k \
    mode=train \
    model.encoder.pretrained_weights=${CKPT} \
    dataset.re10k.roots=[${DATASET_ROOT}] \
    dataset/view_sampler@dataset.re10k.view_sampler=bounded \
    dataset/view_sampler_dataset_specific_config@dataset.re10k.view_sampler=bounded_re10k \
    dataset.re10k.view_sampler.num_context_views=2 \
    data_loader.train.batch_size=${BATCH} \
    trainer.max_steps=${ITERS} \
    trainer.val_check_interval=1000000000 \
    checkpointing.every_n_train_steps=1000000 \
    wandb.mode=disabled \
    wandb.name=timing_train

echo ""
echo "============================================================"
echo "TRAINING timing done. Summary written to: ${TRAIN_TIMING_FILE}"
cat "${TRAIN_TIMING_FILE}"
