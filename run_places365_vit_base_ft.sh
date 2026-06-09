#!/bin/bash
#SBATCH -p batch_vll
#SBATCH --cpus-per-gpu=4
#SBATCH --mem-per-gpu=29G
#SBATCH --time=14-00:00:0

export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_SOCKET_IFNAME=eno1
export NCCL_IB_DISABLE=1

# =============================================================
# Paths
# =============================================================
PROJECT_DIR="/data/yuri1255/projects/devias/ours"
DATA_PATH="/local_datasets/places365"   # raw devkit layout: data_256/<letter>/<class>/*.jpg, flat val_256/*.jpg
                                        # (run_places365_v2.py reads filename,label pairs from
                                        # filelist/places365/{train,val}.csv into <DATA_PATH>/val_256/)

OUTPUT_DIR=$4
MASTER_NODE=$1

cd ${PROJECT_DIR}

# -------------------------------------------------------------------------
# Finetune ViT-Base/16 from timm's ImageNet-21k->1k pretrained weights
# (--pretrained loads `vit_base_patch16_224`'s AugReg checkpoint via
# timm.create_model(..., pretrained=True, num_classes=365, ...); the 1000-way
# head is discarded and a fresh 365-way head is trained from scratch while the
# pretrained backbone is finetuned).
#
# Differences from the from-scratch recipe (run_places365_vit_base.sh):
#   - lr 1e-4 instead of 1e-3   (finetuning a pretrained backbone needs a much
#                                 smaller LR — 1e-3 would destroy the pretrained
#                                 features in the first few steps)
#   - min_lr 1e-6 instead of 1e-5 (keep ~1:100 peak:min ratio at the lower LR)
#   - warmup_epochs 5 instead of 20 (pretrained init is already stable, no need
#                                    for a long warmup)
#   - drop_path 0.1 instead of 0.2 (less regularization needed: the backbone
#                                   already generalizes from ImageNet)
#
# effective_batch = 128 * 8 GPUs * 1 = 1024 (same as from-scratch run, so the
# LR values above are directly comparable / rescale the same way: lr = base * effective_batch/1024)
# -------------------------------------------------------------------------

OMP_NUM_THREADS=1 torchrun \
    --nproc_per_node=$6 \
    --master_port=$3 \
    --node_rank=$2 \
    --master_addr=${MASTER_NODE} \
    ${PROJECT_DIR}/run_places365_v2.py \
    --model vit_base_patch16_224 \
    --pretrained \
    --data_path ${DATA_PATH} \
    --nb_classes 365 \
    --log_dir ${OUTPUT_DIR} \
    --output_dir ${OUTPUT_DIR} \
    --input_size 224 \
    --batch_size 128 \
    --update_freq 1 \
    --opt adamw \
    --lr 1e-4 \
    --opt_betas 0.9 0.999 \
    --weight_decay 0.05 \
    --drop_path 0.1 \
    --epochs 100 \
    --warmup_epochs 5 \
    --warmup_lr 1e-6 \
    --min_lr 1e-6 \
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
