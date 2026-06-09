import argparse
import datetime
import numpy as np
import time
import torch
import torch.backends.cudnn as cudnn
import json
import os
import sys
import random
from functools import partial
from pathlib import Path

_OURS_DIR = os.path.dirname(os.path.abspath(__file__))
if _OURS_DIR not in sys.path:
    sys.path.insert(0, _OURS_DIR)

import utils.utils as utils
from utils.utils import NativeScalerWithGradNormCount as NativeScaler
from utils.utils import multiple_samples_collate
from dataset.datasets import build_dataset

from engine.engine_for_transformation import (
    train_one_epoch as train_one_epoch_transformation,
    validation_one_epoch as validation_one_epoch_transformation,
    final_test as final_test_transformation,
    merge,
)
from engine.engine_for_concat import (
    train_one_epoch as train_one_epoch_concat,
    validation_one_epoch as validation_one_epoch_concat,
    final_test as final_test_concat,
    merge as merge_concat,
)
from loss.hinge_loss import HingeLoss
from model.modeling_transformation import DualEncoderTransformation, DualEncoderConcat


def get_args():
    parser = argparse.ArgumentParser(
        'Dual-Encoder Transformation training and evaluation', add_help=False)

    # ── Training ─────────────────────────────────────────────────────────────
    parser.add_argument('--batch_size', default=12, type=int)
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--update_freq', default=1, type=int)
    parser.add_argument('--save_ckpt_freq', default=50, type=int)

    # ── Model ─────────────────────────────────────────────────────────────────
    parser.add_argument('--dino_ckpt', default='', type=str,
                        help='Path to local DINO ViT-B/16 .pth checkpoint')
    parser.add_argument('--freeze_encoder', action='store_true', default=False,
                        help='Freeze both DINO encoders; train only T matrices')
    parser.add_argument('--use_concat', action='store_true', default=False,
                        help='Use DualEncoderConcat (concat + linear head) instead of action matrix')

    # ── Loss ──────────────────────────────────────────────────────────────────
    parser.add_argument('--margin', type=float, default=1.0,
                        help='Hinge loss margin m')

    # ── Optimizer ─────────────────────────────────────────────────────────────
    parser.add_argument('--opt', default='adamw', type=str)
    parser.add_argument('--opt_eps', default=1e-8, type=float)
    parser.add_argument('--opt_betas', default=None, type=float, nargs='+')
    parser.add_argument('--clip_grad', type=float, default=None)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--weight_decay_end', type=float, default=None)

    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--encoder_lr_scale', type=float, default=0.1,
                        help='LR multiplier for DINO encoder params (relative to --lr)')
    parser.add_argument('--warmup_lr', type=float, default=1e-8)
    parser.add_argument('--min_lr', type=float, default=1e-5)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--warmup_steps', type=int, default=-1)

    # ── Augmentation ──────────────────────────────────────────────────────────
    parser.add_argument('--color_jitter', type=float, default=0.4)
    parser.add_argument('--num_sample', type=int, default=1)
    parser.add_argument('--aa', type=str, default='rand-m7-n4-mstd0.5-inc1')
    parser.add_argument('--smoothing', type=float, default=0.1)
    parser.add_argument('--train_interpolation', type=str, default='bicubic')
    parser.add_argument('--reprob', type=float, default=0.0)
    parser.add_argument('--remode', type=str, default='pixel')
    parser.add_argument('--recount', type=int, default=1)
    parser.add_argument('--resplit', action='store_true', default=False)
    parser.add_argument('--mixup', type=float, default=0.0)
    parser.add_argument('--cutmix', type=float, default=0.0)
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None)
    parser.add_argument('--mixup_prob', type=float, default=1.0)
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5)
    parser.add_argument('--mixup_mode', type=str, default='batch')

    # ── Dataset ───────────────────────────────────────────────────────────────
    parser.add_argument('--data_set', default='UCF101',
                        choices=['Kinetics-400', 'UCF101'], type=str)
    parser.add_argument('--data_path', default='./filelist/ucf101', type=str)
    parser.add_argument('--data_prefix', default='', type=str)
    parser.add_argument('--nb_classes', default=101, type=int)
    parser.add_argument('--imagenet_default_mean_and_std', default=True, action='store_true')
    parser.add_argument('--num_segments', type=int, default=1)
    parser.add_argument('--num_frames', type=int, default=16)
    parser.add_argument('--sampling_rate', type=int, default=4)
    parser.add_argument('--input_size', default=224, type=int)
    parser.add_argument('--short_side_size', type=int, default=224)
    parser.add_argument('--crop_pct', type=float, default=None)
    parser.add_argument('--test_num_segment', type=int, default=2)
    parser.add_argument('--test_num_crop', type=int, default=3)

    # ── Eval / checkpoint ────────────────────────────────────────────────────
    parser.add_argument('--eval', action='store_true', default=False)
    parser.add_argument('--disable_eval_during_finetuning', action='store_true', default=False)
    parser.add_argument('--dist_eval', action='store_true', default=False)
    parser.add_argument('--output_dir', default='', type=str)
    parser.add_argument('--log_dir', default=None, type=str)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='', type=str)
    parser.add_argument('--auto_resume', action='store_true')
    parser.add_argument('--no_auto_resume', action='store_false', dest='auto_resume')
    parser.set_defaults(auto_resume=True)
    parser.add_argument('--save_ckpt', action='store_true')
    parser.add_argument('--no_save_ckpt', action='store_false', dest='save_ckpt')
    parser.set_defaults(save_ckpt=True)
    parser.add_argument('--start_epoch', default=0, type=int)

    # ── Workers / memory ─────────────────────────────────────────────────────
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--pin_mem', action='store_true')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # ── Distributed ───────────────────────────────────────────────────────────
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--local-rank', default=-1, type=int)
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://')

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

    # ── Datasets ─────────────────────────────────────────────────────────────
    dataset_train, args.nb_classes = build_dataset(is_train=True, test_mode=False, args=args)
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
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
        collate_fn=collate_func,
    )
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=int(1.5 * args.batch_size),
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
    ) if dataset_val is not None else None
    data_loader_test = torch.utils.data.DataLoader(
        dataset_test, sampler=sampler_test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
    )

    # ── Model ────────────────────────────────────────────────────────────────
    if args.use_concat:
        model = DualEncoderConcat(
            num_classes=args.nb_classes,
            dino_ckpt=args.dino_ckpt,
            freeze_encoder=args.freeze_encoder,
        )
    else:
        model = DualEncoderTransformation(
            num_classes=args.nb_classes,
            dino_ckpt=args.dino_ckpt,
            freeze_encoder=args.freeze_encoder,
        )
    model.to(device)

    model_without_ddp = model
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model trainable parameters: {n_params:,}")

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=False)
        model_without_ddp = model.module

    # ── Optimizer ─────────────────────────────────────────────────────────────
    encoder_param_ids = {
        id(p)
        for p in list(model_without_ddp.encoder_p.parameters())
           + list(model_without_ddp.encoder_e.parameters())
    }
    other_params   = [p for p in model_without_ddp.parameters()
                      if id(p) not in encoder_param_ids and p.requires_grad]
    encoder_params = [p for p in model_without_ddp.encoder_p.parameters()
                      if p.requires_grad] + \
                     [p for p in model_without_ddp.encoder_e.parameters()
                      if p.requires_grad]

    optimizer = torch.optim.AdamW(
        [
            {'params': other_params,   'lr': args.lr,                         'lr_scale': 1.0},
            {'params': encoder_params, 'lr': args.lr * args.encoder_lr_scale, 'lr_scale': args.encoder_lr_scale},
        ],
        betas=tuple(args.opt_betas) if args.opt_betas else (0.9, 0.999),
        eps=args.opt_eps,
        weight_decay=args.weight_decay,
    )

    loss_scaler = NativeScaler()

    # ── Schedules ────────────────────────────────────────────────────────────
    num_training_steps_per_epoch = len(dataset_train) // (args.batch_size * num_tasks)
    lr_schedule_values = utils.cosine_scheduler(
        args.lr, args.min_lr, args.epochs, num_training_steps_per_epoch,
        warmup_epochs=args.warmup_epochs, warmup_steps=args.warmup_steps,
    )
    wd_end = args.weight_decay_end if args.weight_decay_end else args.weight_decay
    wd_schedule_values = utils.cosine_scheduler(
        args.weight_decay, wd_end, args.epochs, num_training_steps_per_epoch,
    )

    # ── Loss ──────────────────────────────────────────────────────────────────
    if args.use_concat:
        train_criterion = torch.nn.CrossEntropyLoss().to(device)
    else:
        train_criterion = HingeLoss(margin=args.margin).to(device)

    # ── Resume ───────────────────────────────────────────────────────────────
    utils.auto_load_model(
        args=args, model=model, model_without_ddp=model_without_ddp,
        optimizer=optimizer, loss_scaler=loss_scaler)

    _train_fn    = train_one_epoch_concat    if args.use_concat else train_one_epoch_transformation
    _val_fn      = validation_one_epoch_concat if args.use_concat else validation_one_epoch_transformation
    _test_fn     = final_test_concat         if args.use_concat else final_test_transformation
    _merge_fn    = merge_concat              if args.use_concat else merge

    if args.eval:
        preds_file = os.path.join(args.output_dir, str(global_rank) + '.txt')
        _test_fn(data_loader_test, model, device, preds_file, args=args)
        torch.distributed.barrier()
        if global_rank == 0:
            final_top1, final_top5 = _merge_fn(args.output_dir, num_tasks)
            print(f"Top-1: {final_top1:.2f}%  Top-5: {final_top5:.2f}%")
            if args.output_dir and utils.is_main_process():
                with open(os.path.join(args.output_dir, 'log.txt'), 'a') as f:
                    f.write(json.dumps({'Final Top-1': final_top1,
                                        'Final Top-5': final_top5}) + '\n')
        return

    # ── Training loop ─────────────────────────────────────────────────────────
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_accuracy = 0.0

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)

        train_stats = _train_fn(
            model=model,
            criterion=train_criterion,
            data_loader=data_loader_train,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            loss_scaler=loss_scaler,
            max_norm=args.clip_grad,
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
            val_stats = _val_fn(data_loader_val, model, device, args=args)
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
    _test_fn(data_loader_test, model, device, preds_file, args=args)
    torch.distributed.barrier()
    if global_rank == 0:
        final_top1, final_top5 = _merge_fn(args.output_dir, num_tasks)
        print(f"Test Top-1: {final_top1:.2f}%  Top-5: {final_top5:.2f}%")
        if args.output_dir and utils.is_main_process():
            with open(os.path.join(args.output_dir, 'log.txt'), 'a') as f:
                f.write(json.dumps({'Final Top-1': final_top1,
                                    'Final Top-5': final_top5}) + '\n')

    total_time_str = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    print(f'Training time {total_time_str}')


if __name__ == '__main__':
    args = get_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
