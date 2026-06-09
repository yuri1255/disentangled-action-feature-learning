"""
run_slot_concat.py
==================
Training script for DinoSlotConcat:
  - DINO ViT-B/16 encodes two frames (precondition + effect) per video
  - Shared 2-slot AggregationBlock: action slot + scene/background slot
  - Entropy-based Hungarian matching (no scene teacher, no AMD)
  - Entropy regularisation applied directly to slot attention maps
  - Final classification via concat of action slots: Linear(2D, num_classes)
"""

import argparse
import datetime
import json
import math
import os
import random
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn

_OURS_DIR = os.path.dirname(os.path.abspath(__file__))
if _OURS_DIR not in sys.path:
    sys.path.insert(0, _OURS_DIR)

import utils.utils as utils
from utils.utils import NativeScalerWithGradNormCount as NativeScaler
from utils.utils import multiple_samples_collate
from dataset.datasets import build_dataset
from engine.engine_for_slot_concat import (
    train_one_epoch, validation_one_epoch, final_test, merge, extract_attn_maps,
)
from loss.slot_concat_loss import SlotConcatLoss
from model.modeling_slot_concat import DinoSlotConcat
from utils.scene_model import load_scene_model


def get_args():
    parser = argparse.ArgumentParser(
        'DinoSlotConcat — action-slot entropy matching + concat classification',
        add_help=False,
    )

    # ── Training ──────────────────────────────────────────────────────────────
    parser.add_argument('--batch_size',     default=16,  type=int)
    parser.add_argument('--epochs',         default=50,  type=int)
    parser.add_argument('--update_freq',    default=1,   type=int)
    parser.add_argument('--save_ckpt_freq', default=25,  type=int)

    # ── Model ─────────────────────────────────────────────────────────────────
    parser.add_argument('--dino_ckpt',       default='', type=str,
                        help='Path to DINO ViT-B/16 checkpoint (.pth)')
    parser.add_argument('--freeze_encoder',  action='store_true', default=False,
                        help='Freeze both DINO encoders')
    parser.add_argument('--agg_depth',       default=4,  type=int,
                        help='Number of cross-attention layers in AggregationBlock')
    parser.add_argument('--agg_weights_tie', action='store_true', default=False,
                        help='Tie weights across AggregationBlock layers')
    parser.add_argument('--query_type',      default='learned',
                        choices=['learned', 'slot'],
                        help='Slot query initialisation type')

    # ── Scene teacher ─────────────────────────────────────────────────────────
    parser.add_argument('--use_scene',         action='store_true', default=False,
                        help='Enable frozen scene teacher model')
    parser.add_argument('--scene_model_path',  default='', type=str,
                        help='Path to scene model weights (.pt birder or .pth timm)')
    parser.add_argument('--num_scene_classes', default=365, type=int,
                        help='Number of scene classes (Places365 = 365)')
    parser.add_argument('--scene_criterion',   default='CE', choices=['CE', 'KL'],
                        help='Loss type for scene pseudo labels')

    # ── Loss ──────────────────────────────────────────────────────────────────
    parser.add_argument('--matching_mode',       default='action_entropy',
                        choices=['action_entropy', 'action_scene', 'action_only'],
                        help='Hungarian matching cost: action_entropy (default/original), '
                             'action_scene (use scene_head score), action_only (greedy)')
    parser.add_argument('--main_loss_weight',    default=1.0,  type=float,
                        help='Weight for main classification loss (0=disable)')
    parser.add_argument('--action_loss_weight',  default=1.0,  type=float,
                        help='Weight for per-slot action CE loss (0=disable)')
    parser.add_argument('--scene_loss_weight',   default=0.0,  type=float,
                        help='Weight for per-slot scene CE loss (0=disable; needs --use_scene)')
    parser.add_argument('--cosine_loss_weight',  default=1.0,  type=float,
                        help='Weight for cosine diversity loss (0=disable)')
    parser.add_argument('--entropy_loss_weight', default=1.0,  type=float,
                        help='Weight for entropy regularisation (0=disable)')
    parser.add_argument('--entropy_ramp_epochs', default=10,   type=int,
                        help='Linearly ramp entropy weight over this many epochs')
    parser.add_argument('--action_only_matching', action='store_true', default=False,
                        help='[Deprecated] Use --matching_mode action_only instead')

    # ── Optimizer ─────────────────────────────────────────────────────────────
    parser.add_argument('--opt',               default='adamw', type=str)
    parser.add_argument('--opt_eps',           default=1e-8,    type=float)
    parser.add_argument('--opt_betas',         default=None,    type=float, nargs='+')
    parser.add_argument('--clip_grad',         default=None,    type=float)
    parser.add_argument('--weight_decay',      default=0.05,    type=float)
    parser.add_argument('--weight_decay_end',  default=None,    type=float)

    parser.add_argument('--lr',                default=5e-4,  type=float)
    parser.add_argument('--encoder_lr_scale',  default=0.1,   type=float,
                        help='LR multiplier for DINO encoder params')
    parser.add_argument('--agg_lr_scale',      default=0.8,   type=float,
                        help='LR multiplier for AggregationBlock params')
    parser.add_argument('--warmup_lr',         default=1e-8,  type=float)
    parser.add_argument('--min_lr',            default=1e-5,  type=float)
    parser.add_argument('--warmup_epochs',     default=5,     type=int)
    parser.add_argument('--warmup_steps',      default=-1,    type=int)

    # ── Augmentation ──────────────────────────────────────────────────────────
    parser.add_argument('--color_jitter',         default=0.4,   type=float)
    parser.add_argument('--num_sample',           default=1,     type=int)
    parser.add_argument('--aa',    default='rand-m7-n4-mstd0.5-inc1', type=str)
    parser.add_argument('--smoothing',            default=0.1,   type=float)
    parser.add_argument('--train_interpolation',  default='bicubic', type=str)
    parser.add_argument('--reprob',               default=0.0,   type=float)
    parser.add_argument('--remode',               default='pixel', type=str)
    parser.add_argument('--recount',              default=1,     type=int)
    parser.add_argument('--resplit',  action='store_true', default=False)
    parser.add_argument('--mixup',        default=0.0, type=float)
    parser.add_argument('--cutmix',       default=0.0, type=float)
    parser.add_argument('--cutmix_minmax', default=None, type=float, nargs='+')
    parser.add_argument('--mixup_prob',         default=1.0, type=float)
    parser.add_argument('--mixup_switch_prob',  default=0.5, type=float)
    parser.add_argument('--mixup_mode',         default='batch', type=str)

    # ── Dataset ───────────────────────────────────────────────────────────────
    parser.add_argument('--data_set',    default='UCF101',
                        choices=['Kinetics-400', 'UCF101'], type=str)
    parser.add_argument('--data_path',   default='./filelist/ucf101', type=str)
    parser.add_argument('--data_prefix', default='', type=str)
    parser.add_argument('--nb_classes',  default=101, type=int)
    parser.add_argument('--imagenet_default_mean_and_std', default=True, action='store_true')
    parser.add_argument('--num_segments',    default=1,   type=int)
    parser.add_argument('--num_frames',      default=16,  type=int)
    parser.add_argument('--sampling_rate',   default=4,   type=int)
    parser.add_argument('--input_size',      default=224, type=int)
    parser.add_argument('--short_side_size', default=224, type=int)
    parser.add_argument('--crop_pct',        default=None, type=float)
    parser.add_argument('--test_num_segment', default=2,  type=int)
    parser.add_argument('--test_num_crop',    default=3,  type=int)

    # ── Eval / checkpoint ─────────────────────────────────────────────────────
    parser.add_argument('--eval',  action='store_true', default=False)
    parser.add_argument('--disable_eval_during_finetuning', action='store_true', default=False)
    parser.add_argument('--dist_eval', action='store_true', default=False)
    parser.add_argument('--output_dir', default='', type=str)
    parser.add_argument('--log_dir',    default=None, type=str)
    parser.add_argument('--device',     default='cuda')
    parser.add_argument('--seed',       default=0,   type=int)
    parser.add_argument('--resume',     default='',  type=str)
    parser.add_argument('--auto_resume',    action='store_true')
    parser.add_argument('--no_auto_resume', action='store_false', dest='auto_resume')
    parser.set_defaults(auto_resume=True)
    parser.add_argument('--save_ckpt',    action='store_true')
    parser.add_argument('--no_save_ckpt', action='store_false', dest='save_ckpt')
    parser.set_defaults(save_ckpt=True)
    parser.add_argument('--start_epoch', default=0, type=int)

    # ── Workers / memory ──────────────────────────────────────────────────────
    parser.add_argument('--num_workers', default=8,  type=int)
    parser.add_argument('--pin_mem',     action='store_true')
    parser.add_argument('--no_pin_mem',  action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # ── Distributed ───────────────────────────────────────────────────────────
    parser.add_argument('--world_size',  default=1,    type=int)
    parser.add_argument('--local-rank',  default=-1,   type=int)
    parser.add_argument('--local_rank',  default=-1,   type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url',    default='env://')

    return parser.parse_args()


def main(args):
    utils.init_distributed_mode(args)
    print(args)

    device = torch.device(args.device)

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    cudnn.benchmark = True

    # ── Datasets ──────────────────────────────────────────────────────────────
    dataset_train, args.nb_classes = build_dataset(is_train=True,  test_mode=False, args=args)
    dataset_val = None if args.disable_eval_during_finetuning else \
        build_dataset(is_train=False, test_mode=False, args=args)[0]
    dataset_test, _ = build_dataset(is_train=False, test_mode=True, args=args)

    num_tasks   = utils.get_world_size()
    global_rank = utils.get_rank()

    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True)
    if args.dist_eval:
        sampler_val  = torch.utils.data.DistributedSampler(
            dataset_val,  num_replicas=num_tasks, rank=global_rank, shuffle=False) \
            if dataset_val is not None else None
        sampler_test = torch.utils.data.DistributedSampler(
            dataset_test, num_replicas=num_tasks, rank=global_rank, shuffle=False)
    else:
        sampler_val  = torch.utils.data.SequentialSampler(dataset_val) \
            if dataset_val is not None else None
        sampler_test = torch.utils.data.SequentialSampler(dataset_test)

    if global_rank == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, mode=0o777, exist_ok=True)
        log_writer = utils.TensorboardLogger(log_dir=args.log_dir)
    else:
        log_writer = None

    collate_func = partial(multiple_samples_collate, fold=False) \
        if args.num_sample > 1 else None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size, num_workers=args.num_workers,
        pin_memory=args.pin_mem, drop_last=True, collate_fn=collate_func)
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=int(1.5 * args.batch_size), num_workers=args.num_workers,
        pin_memory=args.pin_mem, drop_last=False) if dataset_val is not None else None
    data_loader_test = torch.utils.data.DataLoader(
        dataset_test, sampler=sampler_test,
        batch_size=args.batch_size, num_workers=args.num_workers,
        pin_memory=args.pin_mem, drop_last=False)

    # ── Scene teacher (frozen) ─────────────────────────────────────────────────
    scene_model = None
    if args.use_scene and args.scene_model_path:
        scene_model = load_scene_model(args.scene_model_path, device, args.num_scene_classes)
        print(f'Scene teacher loaded: {args.scene_model_path}')

    # ── Model ─────────────────────────────────────────────────────────────────
    model = DinoSlotConcat(
        num_classes=args.nb_classes,
        dino_ckpt=args.dino_ckpt,
        freeze_encoder=args.freeze_encoder,
        agg_depth=args.agg_depth,
        agg_weights_tie=args.agg_weights_tie,
        query_type=args.query_type,
        num_scene_classes=args.num_scene_classes if args.use_scene else 0,
    )
    model.to(device)

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model trainable parameters: {n_params:,}")

    # ── Optimizer with per-group LR ───────────────────────────────────────────
    encoder_ids = {
        id(p)
        for enc in [model_without_ddp.encoder_p, model_without_ddp.encoder_e]
        for p in enc.parameters()
    }
    agg_ids = {id(p) for p in model_without_ddp.agg_block.parameters()}

    encoder_params = [p for p in model_without_ddp.parameters()
                      if id(p) in encoder_ids and p.requires_grad]
    agg_params     = [p for p in model_without_ddp.parameters()
                      if id(p) in agg_ids and p.requires_grad]
    other_params   = [p for p in model_without_ddp.parameters()
                      if id(p) not in encoder_ids and id(p) not in agg_ids
                      and p.requires_grad]
    # other_params includes: cls_head, scene_head (if any), final_cls_head

    optimizer = torch.optim.AdamW(
        [
            {'params': other_params,   'lr': args.lr,                          'lr_scale': 1.0},
            {'params': agg_params,     'lr': args.lr * args.agg_lr_scale,      'lr_scale': args.agg_lr_scale},
            {'params': encoder_params, 'lr': args.lr * args.encoder_lr_scale,  'lr_scale': args.encoder_lr_scale},
        ],
        betas=tuple(args.opt_betas) if args.opt_betas else (0.9, 0.999),
        eps=args.opt_eps,
        weight_decay=args.weight_decay,
    )
    loss_scaler = NativeScaler()

    # ── LR / WD schedules ─────────────────────────────────────────────────────
    num_training_steps_per_epoch = len(dataset_train) // (args.batch_size * num_tasks)
    lr_schedule_values = utils.cosine_scheduler(
        args.lr, args.min_lr, args.epochs, num_training_steps_per_epoch,
        warmup_epochs=args.warmup_epochs, warmup_steps=args.warmup_steps)
    wd_end = args.weight_decay_end if args.weight_decay_end else args.weight_decay
    wd_schedule_values = utils.cosine_scheduler(
        args.weight_decay, wd_end, args.epochs, num_training_steps_per_epoch)

    # ── Loss ──────────────────────────────────────────────────────────────────
    criterion = SlotConcatLoss(
        num_classes=args.nb_classes,
        matching_mode=args.matching_mode,
        main_loss_weight=args.main_loss_weight,
        action_loss_weight=args.action_loss_weight,
        scene_loss_weight=args.scene_loss_weight,
        cosine_loss_weight=args.cosine_loss_weight,
        entropy_loss_weight=args.entropy_loss_weight,
        ramp_epochs=args.entropy_ramp_epochs,
        action_only_matching=args.action_only_matching,
    ).to(device)

    # ── Resume ────────────────────────────────────────────────────────────────
    utils.auto_load_model(
        args=args, model=model, model_without_ddp=model_without_ddp,
        optimizer=optimizer, loss_scaler=loss_scaler)

    if args.eval:
        preds_file = os.path.join(args.output_dir, str(global_rank) + '.txt')
        final_test(data_loader_test, model, device, preds_file, args=args)
        torch.distributed.barrier()
        if global_rank == 0:
            final_top1, final_top5 = merge(args.output_dir, num_tasks)
            print(f"Top-1: {final_top1:.2f}%  Top-5: {final_top5:.2f}%")
            if args.output_dir and utils.is_main_process():
                with open(os.path.join(args.output_dir, 'log.txt'), 'a') as f:
                    f.write(json.dumps({'Final Top-1': final_top1,
                                        'Final Top-5': final_top5}) + '\n')
        return

    # ── Training loop ─────────────────────────────────────────────────────────
    print(f"Start training for {args.epochs} epochs")
    start_time   = time.time()
    max_accuracy = 0.0

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)

        train_stats = train_one_epoch(
            model=model,
            model_without_ddp=model_without_ddp,
            criterion=criterion,
            data_loader=data_loader_train,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            loss_scaler=loss_scaler,
            max_norm=args.clip_grad,
            scene_model=scene_model,
            log_writer=log_writer,
            start_steps=epoch * num_training_steps_per_epoch,
            lr_schedule_values=lr_schedule_values,
            wd_schedule_values=wd_schedule_values,
            num_training_steps_per_epoch=num_training_steps_per_epoch,
            update_freq=args.update_freq,
            args=args,
        )

        if args.output_dir and args.save_ckpt:
            if (epoch + 1) % args.save_ckpt_freq == 0 or epoch + 1 == args.epochs:
                utils.save_model(
                    args=args, model=model, model_without_ddp=model_without_ddp,
                    optimizer=optimizer, loss_scaler=loss_scaler, epoch=epoch)

        if data_loader_val is not None:
            val_stats = validation_one_epoch(data_loader_val, model, device, args=args)
            print(f"Acc@1: {val_stats['acc1']:.2f}% (best: {max_accuracy:.2f}%)")
            if max_accuracy < val_stats['acc1']:
                max_accuracy = val_stats['acc1']
                if args.output_dir and args.save_ckpt:
                    utils.save_model(
                        args=args, model=model, model_without_ddp=model_without_ddp,
                        optimizer=optimizer, loss_scaler=loss_scaler, epoch='best')
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                         **{f'val_{k}':   v for k, v in val_stats.items()},
                         'epoch': epoch}
        else:
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                         'epoch': epoch}

        if args.output_dir and utils.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, 'log.txt'), 'a') as f:
                f.write(json.dumps(log_stats) + '\n')

    # ── Final test ────────────────────────────────────────────────────────────
    preds_file = os.path.join(args.output_dir, str(global_rank) + '.txt')
    final_test(data_loader_test, model, device, preds_file, args=args)
    torch.distributed.barrier()
    if global_rank == 0:
        final_top1, final_top5 = merge(args.output_dir, num_tasks)
        print(f"Test Top-1: {final_top1:.2f}%  Top-5: {final_top5:.2f}%")
        if args.output_dir and utils.is_main_process():
            with open(os.path.join(args.output_dir, 'log.txt'), 'a') as f:
                f.write(json.dumps({'Final Top-1': final_top1,
                                    'Final Top-5': final_top5}) + '\n')

        best_ckpt = os.path.join(args.output_dir, 'checkpoint-best.pth')
        if os.path.exists(best_ckpt) and data_loader_val is not None:
            print("Extracting slot attention maps from best checkpoint...")
            ckpt = torch.load(best_ckpt, map_location='cpu')
            model_without_ddp.load_state_dict(ckpt['model'])
            attn_data = extract_attn_maps(
                data_loader_val, model_without_ddp, device, max_samples=200)
            attn_path = os.path.join(args.output_dir, 'attn_maps_best.pt')
            torch.save(attn_data, attn_path)
            print(f"Saved attention maps → {attn_path}")

    print(f'Training time {str(datetime.timedelta(seconds=int(time.time() - start_time)))}')


if __name__ == '__main__':
    args = get_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
