#!/usr/bin/env bash
set -euo pipefail


GPU_ID=2
EXP_NAME="ele_HEROS_epoch15"

PROJECT_DIR="/home/ubuntu/WorkSpace_cyy/HEROS"
PYTHON_BIN="/home/ubuntu/anaconda3/envs/pytorch/bin/python"
INFER_SCRIPT="inference.py"

# train_rsum.py saves the best bidirectional-RSum model as:
# best_model/${EXP_NAME}/best_${EXP_NAME}_total_rsum.pth
BEST_MODEL="${PROJECT_DIR}/best_model/${EXP_NAME}/best_${EXP_NAME}_total_rsum.pth"

cd "${PROJECT_DIR}"

mkdir -p logs_infer

LOG_PREFIX="logs_infer/infer_${EXP_NAME}_total_rsum"

# Fail early when the target checkpoint does not exist.
if [[ ! -f "${BEST_MODEL}" ]]; then
  echo "Error: model checkpoint not found:"
  echo "  ${BEST_MODEL}"
  exit 1
fi

setsid env CUDA_VISIBLE_DEVICES=${GPU_ID} PYTHONUNBUFFERED=1 \
  "${PYTHON_BIN}" "${INFER_SCRIPT}" \
  --best_model_path "${BEST_MODEL}" \
  --test_txt_path ./feature/Elephant/test/txt_features_CLIP.pt \
  --test_txt_mask_path ./feature/Elephant/test/txt_masks_CLIP.pt \
  --test_cld_path ./feature/Elephant/test/pc_features_DGCNN.pt \
  --test_link_path ./save/Elephant_link_test.json \
  --txt_block_size 20 \
  --cld_block_size 20 \
  --recall_idx "1,5,10" \
  --d_txt 512 \
  --d_pcd 512 \
  --d_model 512 \
  --nhead 64 \
  --num_layers 6 \
  --dropout 0.1 \
  --hyperbolic_c 1.0 \
  --loss_temp 0.07 \
  --loss_lambda 0.2 \
  --loss_global_local_lambda 0.5 \
  --loss_intra_lambda 0.5 \
  --loss_uncertainty_lambda 0.5 \
  --loss_entail_alpha 0.1 \
  --loss_eta_inter 1.0 \
  --loss_eta_intra 1.2 \
  --loss_global_local_temp 0.07 \
  --num_factors 32 \
  --tau_anchor 0.5 \
  --sigma_radial 1.0 \
  --lambda_radial 1.0 \
  --lambda_reliability_intra 1.0 \
  --lambda_reliability_cross 0.5 \
  --outward_q 2.0 \
  --product_metric l1 \
  > "${LOG_PREFIX}.log" \
  2> "${LOG_PREFIX}.err" &

PID=$!

echo "Started inference: ${EXP_NAME}"
echo "GPU: ${GPU_ID}"
echo "PID: ${PID}"
echo "Checkpoint: ${BEST_MODEL}"
echo "stdout: ${LOG_PREFIX}.log"
echo "stderr: ${LOG_PREFIX}.err"
