#!/bin/bash
#SBATCH -p batch_vll
#SBATCH --cpus-per-gpu=12
#SBATCH --mem-per-gpu=29G
#SBATCH --time=14-00:00:0

export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_SOCKET_IFNAME=enp194s0
export NCCL_IB_DISABLE=1

# =============================================================
# Paths
# =============================================================
PROJECT_DIR="/data/yuri1255/projects/devias/ours"
DATA_PATH="/local_datasets/place365"   # contains train/<class>/*.jpg, val/<class>/*.jpg

OUTPUT_DIR=$4
MASTER_NODE=$1

cd ${PROJECT_DIR}

# -------------------------------------------------------------------------
# From-scratch ViT-Base/16 DeiT-style recipe.
# ViT-Base (86M params) is much lighter than ViT-Large (304M), so a larger
# per-GPU batch fits comfortably under AMP on a 24GB GPU.
#
# LR scaling rule (linear scaling, AdamW "from scratch" ViT recipe):
#   effective_batch = batch_size(per-GPU) * num_gpus($5 nodes * $6 gpus/node) * update_freq
#   --lr below (1e-3) is tuned for effective_batch == 1024
#   if you change GPU count / batch_size / update_freq, rescale:
#       lr = 1e-3 * (effective_batch / 1024)
#   Default here: batch_size=128, update_freq=1 -> 128 * 8 GPUs * 1 = 1024  (matches lr=1e-3)
#
# drop_path / warmup_epochs lowered from the ViT-Large defaults (0.2 / 20)
# to the standard DeiT-Base "from scratch" values (0.1 / 5) — Base is less
# prone to instability/overfitting than Large/Huge.
# -------------------------------------------------------------------------

OMP_NUM_THREADS=1 torchrun \
    --nproc_per_node=$6 \
    --master_port=$3 \
    --node_rank=$2 \
    --master_addr=${MASTER_NODE} \
    ${PROJECT_DIR}/run_places365.py \
    --model vit_base_patch16_224 \
    --data_path ${DATA_PATH} \
    --nb_classes 365 \
    --log_dir ${OUTPUT_DIR} \
    --output_dir ${OUTPUT_DIR} \
    --input_size 224 \
    --batch_size 128 \
    --update_freq 1 \
    --opt adamw \
    --lr 1e-3 \
    --opt_betas 0.9 0.999 \
    --weight_decay 0.05 \
    --drop_path 0.1 \
    --epochs 100 \
    --warmup_epochs 5 \
    --warmup_lr 1e-6 \
    --min_lr 1e-5 \
    --color_jitter 0.4 \
    --aa rand-m9-mstd0.5-inc1 \
    --smoothing 0.1 \
    --reprob 0.25 \
    --mixup 0.8 \
    --cutmix 1.0 \
    --clip_grad 1.0 \
    --save_ckpt_freq 10 \
    --num_workers 12 \
    --dist_eval
