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
from pathlib import Path

_OURS_DIR = os.path.dirname(os.path.abspath(__file__))
if _OURS_DIR not in sys.path:
    sys.path.insert(0, _OURS_DIR)

import timm
from timm.data import Mixup, create_transform
from timm.loss import SoftTargetCrossEntropy, LabelSmoothingCrossEntropy
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torchvision.datasets import ImageFolder

import utils.utils as utils
from utils.utils import NativeScalerWithGradNormCount as NativeScaler
from utils.optim_factory import create_optimizer
from engine.engine_for_places365 import train_one_epoch, evaluate

NUM_PLACES365_CLASSES = 365


def get_args():
    parser = argparse.ArgumentParser(
        'Places365 ViT scene-classifier training/finetuning', add_help=False)

    # ── Training ─────────────────────────────────────────────────────────────
    parser.add_argument('--batch_size', default=64, type=int,
                        help='batch size per GPU (ViT-Large/16 @ 224 + AMP needs ~64 to fit comfortably on a 24GB GPU)')
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--update_freq', default=1, type=int,
                        help='gradient accumulation steps')
    parser.add_argument('--save_ckpt_freq', default=10, type=int)

    # ── Model ─────────────────────────────────────────────────────────────────
    parser.add_argument('--model', default='vit_large_patch16_224', type=str,
                        help='timm model name, e.g. vit_large_patch16_224, vit_huge_patch14_224_in21k')
    parser.add_argument('--pretrained', action='store_true', default=False,
                        help='start from timm ImageNet pretrained weights instead of random init')
    parser.add_argument('--drop_path', type=float, default=0.2,
                        help='stochastic depth rate (recommended 0.2-0.4 for ViT-Large/Huge from scratch)')
    parser.add_argument('--drop', type=float, default=0.0, help='dropout rate')

    # ── Optimizer ─────────────────────────────────────────────────────────────
    parser.add_argument('--opt', default='adamw', type=str)
    parser.add_argument('--opt_eps', default=1e-8, type=float)
    parser.add_argument('--opt_betas', default=None, type=float, nargs='+')
    parser.add_argument('--clip_grad', type=float, default=1.0)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--weight_decay_end', type=float, default=None)

    parser.add_argument('--lr', type=float, default=1e-3,
                        help='peak LR for an effective (world) batch size of 1024 '
                             '(linearly scale: lr = base_lr * total_batch_size / 1024)')
    parser.add_argument('--warmup_lr', type=float, default=1e-6)
    parser.add_argument('--min_lr', type=float, default=1e-5)
    parser.add_argument('--warmup_epochs', type=int, default=20,
                        help='longer warmup (15-20) helps stabilize ViT-Large/Huge trained from scratch')
    parser.add_argument('--warmup_steps', type=int, default=-1)

    # ── Augmentation / regularization (DeiT-style "from scratch" recipe) ─────
    parser.add_argument('--color_jitter', type=float, default=0.4)
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1',
                        help='RandAugment policy, set "none" to disable')
    parser.add_argument('--smoothing', type=float, default=0.1, help='label smoothing')
    parser.add_argument('--train_interpolation', type=str, default='bicubic')
    parser.add_argument('--reprob', type=float, default=0.25, help='random erasing prob')
    parser.add_argument('--remode', type=str, default='pixel')
    parser.add_argument('--recount', type=int, default=1)
    parser.add_argument('--mixup', type=float, default=0.8)
    parser.add_argument('--cutmix', type=float, default=1.0)
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None)
    parser.add_argument('--mixup_prob', type=float, default=1.0)
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5)
    parser.add_argument('--mixup_mode', type=str, default='batch')

    # ── Dataset ───────────────────────────────────────────────────────────────
    # Expects <data_path>/train/<class_name>/*.jpg and <data_path>/val/<class_name>/*.jpg
    # (standard Places365-Standard layout, e.g. /local_datasets/places365_hjw)
    parser.add_argument('--data_path', default='/local_datasets/places365_hjw', type=str)
    parser.add_argument('--nb_classes', default=NUM_PLACES365_CLASSES, type=int)
    parser.add_argument('--input_size', default=224, type=int)
    parser.add_argument('--crop_pct', type=float, default=None)

    # ── Eval / checkpoint ────────────────────────────────────────────────────
    parser.add_argument('--eval', action='store_true', default=False)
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
    parser.add_argument('--num_workers', default=10, type=int)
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


def build_transforms(args):
    mean, std = IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    train_transform = create_transform(
        input_size=args.input_size,
        is_training=True,
        color_jitter=args.color_jitter,
        auto_augment=None if args.aa == 'none' else args.aa,
        interpolation=args.train_interpolation,
        re_prob=args.reprob,
        re_mode=args.remode,
        re_count=args.recount,
        mean=mean,
        std=std,
    )

    crop_pct = args.crop_pct or 0.875
    resize_size = int(args.input_size / crop_pct)
    val_transform = create_transform(
        input_size=args.input_size,
        is_training=False,
        crop_pct=crop_pct,
        interpolation=args.train_interpolation,
        mean=mean,
        std=std,
    )
    return train_transform, val_transform


def main(args):
    utils.init_distributed_mode(args)
    print(args)

    device = torch.device(args.device)

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed(seed)
    cudnn.benchmark = True

    # ── Datasets (standard ImageFolder layout: <data_path>/{train,val}/<class>/*.jpg) ──
    train_transform, val_transform = build_transforms(args)
    dataset_train = ImageFolder(os.path.join(args.data_path, 'train'), transform=train_transform)
    dataset_val = ImageFolder(os.path.join(args.data_path, 'val'), transform=val_transform)
    assert len(dataset_train.classes) == args.nb_classes == len(dataset_val.classes), \
        f'expected {args.nb_classes} classes, found {len(dataset_train.classes)} (train) / {len(dataset_val.classes)} (val)'
    assert dataset_train.classes == dataset_val.classes, 'train/val class-to-index mapping mismatch'

    num_tasks = utils.get_world_size()
    global_rank = utils.get_rank()

    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True)
    if args.dist_eval:
        sampler_val = torch.utils.data.DistributedSampler(
            dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)
    else:
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    if global_rank == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, mode=0o777, exist_ok=True)
        log_writer = utils.TensorboardLogger(log_dir=args.log_dir)
    else:
        log_writer = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=int(1.5 * args.batch_size),
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model = timm.create_model(
        args.model,
        pretrained=args.pretrained,
        num_classes=args.nb_classes,
        drop_rate=args.drop,
        drop_path_rate=args.drop_path,
    )
    model.to(device)

    model_without_ddp = model
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model = {args.model}")
    print(f"Number of trainable params: {n_params:,}")

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=False)
        model_without_ddp = model.module

    # ── Mixup / loss ──────────────────────────────────────────────────────────
    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0 or (args.cutmix_minmax is not None)
    if mixup_active:
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.nb_classes)

    if mixup_fn is not None:
        train_criterion = SoftTargetCrossEntropy()
    elif args.smoothing > 0.:
        train_criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        train_criterion = torch.nn.CrossEntropyLoss()
    train_criterion = train_criterion.to(device)

    # ── Optimizer (no weight decay on biases / norm params, standard for ViT) ─
    optimizer = create_optimizer(args, model_without_ddp)
    loss_scaler = NativeScaler()

    # ── Schedules ────────────────────────────────────────────────────────────
    num_training_steps_per_epoch = len(dataset_train) // (args.batch_size * num_tasks * args.update_freq)
    lr_schedule_values = utils.cosine_scheduler(
        args.lr, args.min_lr, args.epochs, num_training_steps_per_epoch,
        warmup_epochs=args.warmup_epochs, start_warmup_value=args.warmup_lr,
        warmup_steps=args.warmup_steps,
    )
    wd_end = args.weight_decay_end if args.weight_decay_end else args.weight_decay
    wd_schedule_values = utils.cosine_scheduler(
        args.weight_decay, wd_end, args.epochs, num_training_steps_per_epoch,
    )
    print(f"LR schedule: base={args.lr:.2e} -> min={args.min_lr:.2e}, "
          f"warmup_epochs={args.warmup_epochs}, steps/epoch={num_training_steps_per_epoch}")

    # ── Resume ───────────────────────────────────────────────────────────────
    utils.auto_load_model(
        args=args, model=model, model_without_ddp=model_without_ddp,
        optimizer=optimizer, loss_scaler=loss_scaler)

    if args.eval:
        val_stats = evaluate(data_loader_val, model, device)
        print(f"[EVAL] Acc@1: {val_stats['acc1']:.2f}%  Acc@5: {val_stats['acc5']:.2f}%")
        return

    # ── Training loop ─────────────────────────────────────────────────────────
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_accuracy = 0.0

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)

        train_stats = train_one_epoch(
            model=model,
            criterion=train_criterion,
            data_loader=data_loader_train,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            loss_scaler=loss_scaler,
            max_norm=args.clip_grad,
            mixup_fn=mixup_fn,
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

        val_stats = evaluate(data_loader_val, model, device)
        print(f"Acc@1: {val_stats['acc1']:.2f}%  Acc@5: {val_stats['acc5']:.2f}%  (best Acc@1: {max_accuracy:.2f}%)")
        if max_accuracy < val_stats['acc1']:
            max_accuracy = val_stats['acc1']
            if args.output_dir and args.save_ckpt:
                utils.save_model(
                    args=args, model=model, model_without_ddp=model_without_ddp,
                    optimizer=optimizer, loss_scaler=loss_scaler, epoch='best')

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                     **{f'val_{k}': v for k, v in val_stats.items()},
                     'epoch': epoch, 'n_parameters': n_params}

        if args.output_dir and utils.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, 'log.txt'), 'a') as f:
                f.write(json.dumps(log_stats) + '\n')

    total_time_str = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    print(f'Training time {total_time_str}')
    print(f'Best Acc@1: {max_accuracy:.2f}%  (checkpoint saved as checkpoint-best.pth)')


if __name__ == '__main__':
    args = get_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
