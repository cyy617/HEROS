#!/usr/bin/env bash
set -euo pipefail

GPU_ID=3
EXP_NAME="ele_HEROS_epoch15"
PROJECT_DIR="/home/ubuntu/WorkSpace_cyy/HEROS"
PYTHON_BIN="/home/ubuntu/anaconda3/envs/pytorch/bin/python"
TRAIN_SCRIPT="train_rsum.py"

cd "${PROJECT_DIR}"

mkdir -p logs_new
mkdir -p "best_model/${EXP_NAME}"
mkdir -p "checkpoint/${EXP_NAME}"

setsid env CUDA_VISIBLE_DEVICES=${GPU_ID} PYTHONUNBUFFERED=1 "${PYTHON_BIN}" "${TRAIN_SCRIPT}" \
  --exp_name "${EXP_NAME}" \
  --save_model_path "./best_model/${EXP_NAME}/best_${EXP_NAME}.pth" \
  --checkpoint_path "./checkpoint/${EXP_NAME}/ckpt_${EXP_NAME}.pth" \
  --train_txt_path ./feature/Elephant/train/txt_features_CLIP.pt \
  --train_txt_mask_path ./feature/Elephant/train/txt_masks_CLIP.pt \
  --train_cld_path ./feature/Elephant/train/pc_features_DGCNN.pt \
  --train_link_path ./save/Elephant_link_train.json \
  --test_txt_path ./feature/Elephant/test/txt_features_CLIP.pt \
  --test_txt_mask_path ./feature/Elephant/test/txt_masks_CLIP.pt \
  --test_cld_path ./feature/Elephant/test/pc_features_DGCNN.pt \
  --test_link_path ./save/Elephant_link_test.json \
  --d_txt 512 \
  --d_pcd 512 \
  --d_model 512 \
  --batch_size 128 \
  --num_epochs 15 \
  --warmup_ratio 0.1 \
  --nhead 64 \
  --num_layers 6 \
  --dropout 0.1 \
  --hyperbolic_c 1.0 \
  --loss_lambda 0.2 \
  --loss_global_local_lambda 0.5 \
  --loss_intra_lambda 0.5 \
  --loss_rel_lambda 0.5 \
  --loss_entail_alpha 0.1 \
  --loss_eta_inter 1.0 \
  --loss_eta_intra 1.2 \
  --num_factors 32 \
  --tau_anchor 0.5 \
  --sigma_radial 1.0 \
  --lambda_radial 1.0 \
  --lambda_reliability_intra 1.0 \
  --lambda_reliability_cross 0.5 \
  --grad_clip 1.0 \
  --checkpoint_interval 10 \
  --num_workers 0 \
  --log_interval 20 \
  --learning_rate 0.001 \
  --loss_temp 0.07 \
  --loss_global_local_temp 0.07 \
  --outward_q 2.0 \
  --product_metric l1 \
  > "logs_new/${EXP_NAME}.log" \
  2> "logs_new/${EXP_NAME}.err" &

PID=$!
echo "Started ${EXP_NAME}"
echo "GPU: ${GPU_ID}"
echo "PID: ${PID}"
echo "stdout: logs_new/${EXP_NAME}.log"
echo "stderr: logs_new/${EXP_NAME}.err"
echo "best model dir: best_model/${EXP_NAME}"
echo "checkpoint: checkpoint/${EXP_NAME}/ckpt_${EXP_NAME}.pth"
