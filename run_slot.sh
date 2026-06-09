#!/bin/bash
#SBATCH -p batch_vll
#SBATCH --cpus-per-gpu=4
#SBATCH --mem-per-gpu=29G
#SBATCH --time=4-00:00:0

export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_SOCKET_IFNAME=eno1
export NCCL_IB_DISABLE=1

# =============================================================
# Paths
# =============================================================
PROJECT_DIR="/data/yuri1255/projects/devias/ours"
DATA_PATH="/data/yuri1255/projects/devias/ours/filelist/ucf101"
DATA_PREFIX="/local_datasets/ucf101/videos"
DINO_CKPT="/data/yuri1255/projects/devias/dino_vitb16_pretrain.pth"
SCENE_CKPT="/data/yuri1255/projects/devias/scene_model_ckpt.pth"

OUTPUT_DIR=$4
MASTER_NODE=$1

cd ${PROJECT_DIR}

OMP_NUM_THREADS=1 torchrun \
    --nproc_per_node=$6 \
    --master_port=$3 \
    --node_rank=$2 \
    --master_addr=${MASTER_NODE} \
    ${PROJECT_DIR}/run_slot_finetuning.py \
    --data_set UCF101 \
    --nb_classes 101 \
    --data_path ${DATA_PATH} \
    --data_prefix ${DATA_PREFIX} \
    --log_dir ${OUTPUT_DIR} \
    --output_dir ${OUTPUT_DIR} \
    --input_size 224 \
    --short_side_size 224 \
    --save_ckpt_freq 50 \
    --num_frames 16 \
    --sampling_rate 4 \
    --num_sample 1 \
    --opt adamw \
    --lr 5e-4 \
    --encoder_lr_scale 0.1 \
    --agg_lr_scale 0.8 \
    --opt_betas 0.9 0.999 \
    --weight_decay 0.05 \
    --epochs 100 \
    --test_num_segment 2 \
    --test_num_crop 3 \
    --dist_eval \
    --batch_size 12 \
    --warmup_lr 1e-8 \
    --min_lr 1e-5 \
    --num_workers 8 \
    --dino_ckpt ${DINO_CKPT} \
    --agg_depth 4 \
    --use_scene \
    --scene_model_path ${SCENE_CKPT} \
    --scene_criterion KL \
    --scene_loss_weight 1.0 \
    --num_scene_classes 365
