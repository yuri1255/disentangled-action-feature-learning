import os
import sys
import math
import numpy as np
from typing import Iterable, Optional

import torch
from timm.utils import accuracy
from scipy.special import softmax
from multiprocessing import Pool

_OURS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
if _OURS_DIR not in sys.path:
    sys.path.insert(0, _OURS_DIR)

import utils.utils as utils


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one_epoch(model: torch.nn.Module,
                    criterion: torch.nn.Module,
                    data_loader: Iterable,
                    optimizer: torch.optim.Optimizer,
                    device: torch.device,
                    epoch: int,
                    loss_scaler,
                    max_norm: float = 0,
                    log_writer=None,
                    start_steps: int = None,
                    lr_schedule_values=None,
                    wd_schedule_values=None,
                    num_training_steps_per_epoch: int = None,
                    update_freq: int = 1,
                    args=None):

    model.train(True)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('min_lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = f'Epoch: [{epoch}]'
    print_freq = 10

    optimizer.zero_grad()

    for data_iter_step, (samples, targets, _, _) in enumerate(
            metric_logger.log_every(data_loader, print_freq, header)):

        step = data_iter_step // update_freq
        if step >= num_training_steps_per_epoch:
            continue

        global_step = start_steps + step
        if lr_schedule_values is not None and data_iter_step % update_freq == 0:
            for param_group in optimizer.param_groups:
                if 'lr_scale' in param_group:
                    param_group['lr'] = lr_schedule_values[global_step] * param_group['lr_scale']
                else:
                    param_group['lr'] = lr_schedule_values[global_step]
            if wd_schedule_values is not None:
                for param_group in optimizer.param_groups:
                    if param_group['weight_decay'] > 0:
                        param_group['weight_decay'] = wd_schedule_values[global_step]

        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.cuda.amp.autocast():
            distances, f_p, f_e, slot_info = model(samples)
            loss = criterion(distances, targets)

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training")
            sys.exit(1)

        # gradient accumulation
        loss = loss / update_freq
        is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
        loss_scaler(loss, optimizer, clip_grad=max_norm,
                    parameters=model.parameters(),
                    create_graph=is_second_order,
                    update_grad=(data_iter_step + 1) % update_freq == 0)
        if (data_iter_step + 1) % update_freq == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        preds = distances.argmin(dim=1)
        acc1 = (preds == targets).float().mean() * 100.0
        metric_logger.update(loss=loss_value)
        metric_logger.update(acc1=acc1.item())

        min_lr = 10.0
        max_lr = 0.0
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group['lr'])
            max_lr = max(max_lr, group['lr'])
        metric_logger.update(lr=max_lr)
        metric_logger.update(min_lr=min_lr)

        if log_writer is not None and (data_iter_step + 1) % update_freq == 0:
            log_writer.update(loss=loss_value, head='loss', step=global_step)
            log_writer.update(acc1=acc1.item(), head='perf', step=global_step)
            log_writer.update(lr=max_lr, head='opt', step=global_step)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def validation_one_epoch(data_loader, model, device, args=None):
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Val:'

    model.eval()

    for batch in metric_logger.log_every(data_loader, 50, header):
        videos = batch[0].to(device, non_blocking=True)
        target = batch[1].to(device, non_blocking=True)
        batch_size = videos.shape[0]

        with torch.cuda.amp.autocast():
            distances, _, _, _ = model(videos)

        # classification: argmin distance
        preds = distances.argmin(dim=1)  # (B,)
        # For top-5 we use negative distances as "logits"
        neg_dist = -distances
        acc1, acc5 = accuracy(neg_dist, target, topk=(1, 5))

        # hinge loss for monitoring
        pos_dist = distances[torch.arange(batch_size, device=device), target]
        violations = args.margin + pos_dist.unsqueeze(1) - distances
        violations[torch.arange(batch_size, device=device), target] = 0.0
        loss = torch.clamp(violations, min=0.0).sum(dim=1).mean()

        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
        metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)

    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.loss))
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


# ---------------------------------------------------------------------------
# Final test (multi-segment / multi-crop aggregation)
# ---------------------------------------------------------------------------

@torch.no_grad()
def final_test(data_loader, model, device, file, args=None):
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    model.eval()
    final_result = []

    for batch in metric_logger.log_every(data_loader, 100, header):
        videos    = batch[0].to(device, non_blocking=True)
        target    = batch[1].to(device, non_blocking=True)
        ids       = batch[2]
        chunk_nb  = batch[3]
        split_nb  = batch[4]

        with torch.cuda.amp.autocast():
            distances, _, _, _ = model(videos)

        # Store negative distances as scores (higher = better)
        neg_dist = -distances

        for i in range(neg_dist.size(0)):
            string = "{} {} {} {} {}\n".format(
                ids[i],
                str(neg_dist.data[i].cpu().numpy().tolist()),
                str(int(target[i].cpu().numpy())),
                str(int(chunk_nb[i].cpu().numpy())),
                str(int(split_nb[i].cpu().numpy())),
            )
            final_result.append(string)

        acc1, acc5 = accuracy(neg_dist, target, topk=(1, 5))
        batch_size = videos.shape[0]

        pos_dist = distances[torch.arange(batch_size, device=device), target]
        violations = args.margin + pos_dist.unsqueeze(1) - distances
        violations[torch.arange(batch_size, device=device), target] = 0.0
        loss = torch.clamp(violations, min=0.0).sum(dim=1).mean()

        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
        metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)

    if not os.path.exists(file):
        os.mknod(file)
    with open(file, 'w') as f:
        f.write("{}, {}\n".format(
            metric_logger.acc1.global_avg, metric_logger.acc5.global_avg))
        for line in final_result:
            f.write(line)

    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.loss))
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


# ---------------------------------------------------------------------------
# Multi-crop merging (reuses DEVIAS pattern)
# ---------------------------------------------------------------------------

def _compute_video(lst):
    i, video_id, data, label = lst
    feat = [np.array(x) for x in data]
    feat = np.mean(feat, axis=0)
    pred = np.argmax(feat)
    top1 = (int(pred) == int(label)) * 1.0
    top5 = (int(label) in np.argsort(feat)[::-1][:5]) * 1.0
    return [pred, top1, top5, int(label)]


def merge(eval_path, num_tasks):
    dict_feats = {}
    dict_label = {}
    dict_pos   = {}

    for x in range(num_tasks):
        file = os.path.join(eval_path, str(x) + '.txt')
        lines = open(file, 'r').readlines()[1:]
        for line in lines:
            line = line.strip()
            name     = line.split('[')[0]
            label    = line.split(']')[1].split(' ')[1]
            chunk_nb = line.split(']')[1].split(' ')[2]
            split_nb = line.split(']')[1].split(' ')[3]
            data     = np.fromstring(line.split('[')[1].split(']')[0], dtype=float, sep=',')
            data     = softmax(data)
            if name not in dict_feats:
                dict_feats[name] = []
                dict_label[name] = 0
                dict_pos[name]   = []
            if chunk_nb + split_nb in dict_pos[name]:
                continue
            dict_feats[name].append(data)
            dict_pos[name].append(chunk_nb + split_nb)
            dict_label[name] = label

    input_lst = [[i, item, dict_feats[item], dict_label[item]]
                 for i, item in enumerate(dict_feats)]
    p   = Pool(min(64, len(input_lst)))
    ans = p.map(_compute_video, input_lst)
    p.close()

    top1 = np.mean([x[1] for x in ans])
    top5 = np.mean([x[2] for x in ans])
    return top1 * 100, top5 * 100
