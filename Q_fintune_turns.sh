#!/bin/bash
# =============================================================================
# Multi-GPU fine-tuning launcher for Qwen2.5-VL with a 3D molecular encoder,
# with optional MMTG-Loss (QE-Catalytic, Sec. 3.4).
#
# Every path / address below is a generic placeholder. Override with env vars:
#   MODEL_PATH=/path/to/checkpoint OUTPUT_DIR=./checkpoints/my_run \
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash Q_fintune_turns.sh
# Run from the directory that contains qwen-vl-finetune/.
# =============================================================================

# ----------------------
# Paths and datasets
# ----------------------
MODEL_PATH="${MODEL_PATH:-/path/to/pretrained_checkpoint}"   # local checkpoint dir or HF model id
OUTPUT_DIR="${OUTPUT_DIR:-./checkpoints/qwen2.5-vl-3b-mmtg}"
CACHE_DIR="${CACHE_DIR:-./cache}"
DATASETS="${DATASETS:-MOLECULE_RELAXED_ENERGY_CIF_24k_design%100}"   # registered dataset name; "%100" = use 100% of it

if [[ "$MODEL_PATH" == /path/to/* ]]; then
    echo "[ERROR] Please set MODEL_PATH, e.g. MODEL_PATH=/path/to/checkpoint bash $0" >&2
    exit 1
fi

# ----------------------
# MMTG-Loss (QE-Catalytic, Sec. 3.4)
# ----------------------
# MMTG_MODE: mmtg   -> forward property-prediction turns use
#                      L_MMTG = L_max * (2 + lambda * tanh(L_min)); all other turns use CE
#            linear -> forward property-prediction turns use w * L_MAE + L_CE (Eq. 1 baseline / ablation)
#            ce     -> autoregressive CE only (original behaviour)
MMTG_MODE="${MMTG_MODE:-mmtg}"
MMTG_LAMBDA="${MMTG_LAMBDA:-1.0}"                # tanh gate coefficient, must be in (0, 1]
MMTG_LINEAR_WEIGHT="${MMTG_LINEAR_WEIGHT:-1.0}"  # only used in "linear" mode
MMTG_REG_LOSS="${MMTG_REG_LOSS:-mae}"            # mae (paper) | smooth_l1
ENERGY_MEAN="${ENERGY_MEAN:-0.0}"                # energy normalisation (eV); (0, 1) = MAE computed directly in eV
ENERGY_STD="${ENERGY_STD:-1.0}"

# ----------------------
# Distributed setup
# ----------------------
# Only the listed GPUs are visible; torchrun renumbers them from 0.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
# One process per visible GPU (derived from CUDA_VISIBLE_DEVICES unless set explicitly).
NPROC_PER_NODE="${NPROC_PER_NODE:-$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)}"

# NCCL settings (avoid communication hangs)
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-1800}"              # seconds (30 min)
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"  # network interface used by NCCL; adjust to your machine

MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"                    # master node address (127.0.0.1 for single-node runs)
MASTER_PORT="${MASTER_PORT:-$(shuf -i 20000-29999 -n 1)}"  # random port to avoid collisions

# ----------------------
# Performance note
# ----------------------
# CUDA_LAUNCH_BLOCKING=1 makes CUDA calls synchronous and slows training down significantly.
# Enable it only to debug CUDA errors such as "device-side assert triggered".
# export CUDA_LAUNCH_BLOCKING=1

echo "========= model:        ${MODEL_PATH}"
echo "========= output:       ${OUTPUT_DIR}"
echo "========= GPUs:         ${CUDA_VISIBLE_DEVICES} (${NPROC_PER_NODE} processes)"
echo "========= loss mode:    ${MMTG_MODE} (lambda=${MMTG_LAMBDA})"
echo "========= data_flatten: False"

# ----------------------
# Launch training
# ----------------------
torchrun --nproc_per_node="$NPROC_PER_NODE" \
         --master_addr="$MASTER_ADDR" \
         --master_port="$MASTER_PORT" \
         ./qwen-vl-finetune/qwenvl/train/train_qwen.py \
         --model_name_or_path "$MODEL_PATH" \
         --tune_mm_llm True \
         --tune_mm_vision True \
         --tune_mm_mlp True \
         --dataset_use "$DATASETS" \
         --output_dir "$OUTPUT_DIR" \
         --cache_dir "$CACHE_DIR" \
         --bf16 True \
         --per_device_train_batch_size 1 \
         --gradient_accumulation_steps 4 \
         --learning_rate 5e-5 \
         --mm_projector_lr 5e-5 \
         --vision_tower_lr 5e-5 \
         --optim adamw_torch \
         --model_max_length 9120 \
         --data_flatten False \
         --data_packing False \
         --max_pixels 451584 \
         --min_pixels 12544 \
         --base_interval 2 \
         --video_max_frames 8 \
         --video_min_frames 3 \
         --video_max_frame_pixels 1304576 \
         --video_min_frame_pixels 200704 \
         --num_train_epochs 3 \
         --warmup_ratio 0.03 \
         --lr_scheduler_type "cosine" \
         --weight_decay 0.01 \
         --logging_steps 1 \
         --save_steps 5000 \
         --save_total_limit 3 \
         --max_grad_norm 1.0 \
         --dataloader_num_workers 0 \
         --deepspeed ./qwen-vl-finetune/scripts/zero2_debug.json \
         --mmtg_mode "$MMTG_MODE" \
         --mmtg_lambda "$MMTG_LAMBDA" \
         --mmtg_linear_weight "$MMTG_LINEAR_WEIGHT" \
         --mmtg_reg_loss "$MMTG_REG_LOSS" \
         --energy_mean "$ENERGY_MEAN" \
         --energy_std "$ENERGY_STD"
