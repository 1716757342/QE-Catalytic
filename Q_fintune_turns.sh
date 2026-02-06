#!/bin/bash

### Qwen-VL training launch script (multi-GPU) ###

echo "========= Script check: data_flatten set to False ========="
echo "========= GPU check: using 4 GPUs ========="
echo "========= Text-only training ========="

# ======================
# Paths and dataset configuration
# ======================
# Update these paths for your environment.
MODEL_PATH="/home/dataset-local/liyanjie/Qwen2.5-VL-main/checkpoints/checkpoint-135000"
OUTPUT_DIR="./checkpoints/Qwen-fintune-eqt-mlp-3b-CIF-340k-24k-design-V3"
CACHE_DIR="./cache"
DATASETS="MOLECULE_RELAXED_ENERGY_CIF_24k_design%100"

# ======================
# Distributed training configuration
# ======================
# CUDA_VISIBLE_DEVICES limits visible GPUs; torchrun reindexes them from 0.
export CUDA_VISIBLE_DEVICES="0,1,2,3"
NPROC_PER_NODE=4 # Must match the number of visible GPUs

# NCCL settings (avoid communication hangs)
export NCCL_TIMEOUT=1800  
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=eth0

MASTER_ADDR="10.233.152.110"                     # Required: master node IP
MASTER_PORT=$(shuf -i 20000-29999 -n 1)     # Random port to avoid conflicts

# ======================
# Performance note
# ======================
# CUDA_LAUNCH_BLOCKING is for debugging CUDA errors and slows training.
# Only enable when troubleshooting device-side asserts.
# export CUDA_LAUNCH_BLOCKING=1

torchrun --nproc_per_node=$NPROC_PER_NODE \
         --master_addr=$MASTER_ADDR \
         --master_port=$MASTER_PORT \
         ./qwen-vl-finetune/qwenvl/train/train_qwen.py \
         --model_name_or_path $MODEL_PATH \
         --tune_mm_llm True \
         --tune_mm_vision True \
         --tune_mm_mlp True \
         --dataset_use $DATASETS \
         --output_dir $OUTPUT_DIR \
         --cache_dir $CACHE_DIR \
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
         --deepspeed ./qwen-vl-finetune/scripts/zero2_debug.json