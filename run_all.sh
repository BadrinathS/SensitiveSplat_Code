#!/bin/bash
# RE10K + ACID pruning sweeps. Parallel by default; pass --sequential for one GPU.

set -euo pipefail

# ---- config ----

GPU_RE10K=2
GPU_ACID=1

CKPT_RE10K="/path/to/re10k_checkpoint.ckpt"        # FILL HERE
CKPT_ACID="/path/to/acid_checkpoint.ckpt"          # FILL HERE

EVAL_INDEX_RE10K="$(pwd)/assets/evaluation_index_re10k.json"
EVAL_INDEX_ACID="$(pwd)/assets/evaluation_index_acid.json"

DATASET_ROOT_RE10K="/path/to/re10k"                # FILL HERE
DATASET_ROOT_ACID="/path/to/acid"                  # FILL HERE

OUTPUT_DIR="$(pwd)/outputs/test"
LOG_DIR="$(pwd)/logs"

# Scene(s) to evaluate per dataset — space-separated, comma-joined automatically.
# Leave as a single scene for a quick smoke test, or list many for a full sweep.
SCENES_RE10K="0f7e8bf1137abcac"
SCENES_ACID="ef23d5c34272cf9c"

# All fractions evaluated in a single model load
PRUNE_LIST="[0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7]"

SAVE_IMAGE=true
SAVE_VIDEO=true
SAVE_COMPARE=true
SAVE_POINTMAPS=true
SAVE_PLY=true
COMPUTE_SCORES=true

# helpers
run_sweep() {
    local DATASET="$1"      # re10k | acid
    local EXPERIMENT="$2"   # re10k | acid
    local DATASET_NAME="$3" # realestate10k | acid
    local GPU="$4"
    local CKPT="$5"
    local EVAL_INDEX="$6"
    local DATASET_ROOT="$7"
    local SCENES="$8"

    local SCENE_FILTER
    SCENE_FILTER="$(echo "$SCENES" | tr ' ' ',')"

    echo "=== ${DATASET_NAME^^} sweep starting (GPU ${GPU}) ==="
    echo "    scenes : ${SCENE_FILTER}"
    echo "    fracs  : ${PRUNE_LIST}  (single model load)"
    echo ""

    CUDA_VISIBLE_DEVICES=${GPU} python -m src.main \
        +experiment=${EXPERIMENT} \
        mode=test \
        checkpointing.load=${CKPT} \
        dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
        dataset.re10k.view_sampler.index_path=${EVAL_INDEX} \
        dataset.re10k.roots=[${DATASET_ROOT}] \
        test.output_path=${OUTPUT_DIR} \
        test.dataset_name=${DATASET_NAME} \
        "test.fractions_to_prune=${PRUNE_LIST}" \
        "test.scene_filter='${SCENE_FILTER}'" \
        test.max_scenes=-1 \
        test.save_image=${SAVE_IMAGE} \
        test.save_video=${SAVE_VIDEO} \
        test.save_compare=${SAVE_COMPARE} \
        test.save_pointmaps=${SAVE_POINTMAPS} \
        test.save_ply=${SAVE_PLY} \
        test.compute_scores=${COMPUTE_SCORES} \
        wandb.name=${DATASET}_sweep

    echo ""
    echo "=== ${DATASET_NAME^^} sweep done — ${OUTPUT_DIR}/${DATASET_NAME}/ ==="
}

# main
SEQUENTIAL=false
if [[ "${1:-}" == "--sequential" ]]; then
    SEQUENTIAL=true
fi

mkdir -p "${LOG_DIR}"
TS="$(date +%Y%m%d_%H%M%S)"

if [[ "${SEQUENTIAL}" == "true" ]]; then
    echo "Running RE10K then ACID sequentially on GPU ${GPU_RE10K}"
    echo "============================================================"
    run_sweep re10k re10k realestate10k \
        "${GPU_RE10K}" "${CKPT_RE10K}" "${EVAL_INDEX_RE10K}" "${DATASET_ROOT_RE10K}" "${SCENES_RE10K}"
    run_sweep acid acid acid \
        "${GPU_RE10K}" "${CKPT_ACID}" "${EVAL_INDEX_ACID}" "${DATASET_ROOT_ACID}" "${SCENES_ACID}"
else
    echo "Running RE10K (GPU ${GPU_RE10K}) and ACID (GPU ${GPU_ACID}) in parallel"
    echo "Logs: ${LOG_DIR}/re10k_${TS}.log  |  ${LOG_DIR}/acid_${TS}.log"
    echo "============================================================"

    run_sweep re10k re10k realestate10k \
        "${GPU_RE10K}" "${CKPT_RE10K}" "${EVAL_INDEX_RE10K}" "${DATASET_ROOT_RE10K}" "${SCENES_RE10K}" \
        > "${LOG_DIR}/re10k_${TS}.log" 2>&1 &
    PID_RE10K=$!

    run_sweep acid acid acid \
        "${GPU_ACID}" "${CKPT_ACID}" "${EVAL_INDEX_ACID}" "${DATASET_ROOT_ACID}" "${SCENES_ACID}" \
        > "${LOG_DIR}/acid_${TS}.log" 2>&1 &
    PID_ACID=$!

    echo "RE10K PID: ${PID_RE10K}  |  ACID PID: ${PID_ACID}"
    echo "Follow logs:"
    echo "  tail -f ${LOG_DIR}/re10k_${TS}.log"
    echo "  tail -f ${LOG_DIR}/acid_${TS}.log"
    echo ""

    wait ${PID_RE10K} && echo "RE10K done." || echo "RE10K FAILED (check log)."
    wait ${PID_ACID}  && echo "ACID done."  || echo "ACID FAILED (check log)."
fi

echo ""
echo "============================================================"
echo "All done. Outputs in: ${OUTPUT_DIR}/"
echo "  realestate10k/prune_X.XX/{scene}/"
echo "  acid/prune_X.XX/{scene}/"
