import os
import sys
import math
import numpy as np
from typing import Iterable, Optional

import torch
import torch.nn as nn
from einops import reduce as einops_reduce
from timm.utils import accuracy
from scipy.special import softmax as scipy_softmax
from multiprocessing import Pool

_OURS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
if _OURS_DIR not in sys.path:
    sys.path.insert(0, _OURS_DIR)

import utils.utils as utils


def _get_scene_target(scene_model, videos, scene_criterion='CE'):
    """frozen scene teacher에서 pseudo label 추출."""
    T = videos.shape[2]
    frame_p = videos[:, :, T // 3,     :, :]
    frame_e = videos[:, :, 2 * T // 3, :, :]
    with torch.no_grad():
        logit_p = scene_model(frame_p)
        logit_e = scene_model(frame_e)
    teacher_logit = (logit_p + logit_e) / 2.0
    if scene_criterion == 'KL':
        return teacher_logit                          # raw logits for KL (not yet used)
    return torch.argmax(teacher_logit, dim=1)         # hard labels for CE


def train_one_epoch(
    model:            nn.Module,
    model_without_ddp: nn.Module,
    criterion:        nn.Module,
    data_loader:      Iterable,
    optimizer:        torch.optim.Optimizer,
    device:           torch.device,
    epoch:            int,
    loss_scaler,
    max_norm:         float = 0,
    scene_model:      nn.Module = None,
    log_writer=None,
    start_steps:      int = None,
    lr_schedule_values=None,
    wd_schedule_values=None,
    num_training_steps_per_epoch: int = None,
    update_freq:      int = 1,
    args=None,
):
    model.train(True)
    if scene_model is not None:
        scene_model.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr',     utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('min_lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = f'Epoch: [{epoch}]'

    optimizer.zero_grad()

    scene_criterion = getattr(args, 'scene_criterion', 'CE') if args else 'CE'

    for data_iter_step, (samples, targets, _, _) in enumerate(
            metric_logger.log_every(data_loader, 10, header)):

        step = data_iter_step // update_freq
        if step >= num_training_steps_per_epoch:
            continue

        global_step = start_steps + step
        if lr_schedule_values is not None and data_iter_step % update_freq == 0:
            for pg in optimizer.param_groups:
                pg['lr'] = lr_schedule_values[global_step] * pg.get('lr_scale', 1.0)
            if wd_schedule_values is not None:
                for pg in optimizer.param_groups:
                    if pg['weight_decay'] > 0:
                        pg['weight_decay'] = wd_schedule_values[global_step]

        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        scene_target = None
        if scene_model is not None:
            scene_target = _get_scene_target(scene_model, samples, scene_criterion)

        with torch.cuda.amp.autocast():
            logits, aux = model(samples)
            total_loss, train_logits, loss_dict = criterion(
                model_without_ddp, logits, aux, targets,
                scene_target=scene_target, current_epoch=epoch,
            )

        loss_value = total_loss.item()
        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training")
            sys.exit(1)

        is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
        if loss_scaler is not None:
            loss_scaler(
                total_loss / update_freq, optimizer,
                clip_grad=max_norm,
                parameters=model.parameters(),
                create_graph=is_second_order,
                update_grad=(data_iter_step + 1) % update_freq == 0,
            )
        else:
            (total_loss / update_freq).backward()

        if (data_iter_step + 1) % update_freq == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        acc1, acc5 = accuracy(train_logits, targets, topk=(1, 5))
        metric_logger.update(loss=loss_value)
        for k, v in loss_dict.items():
            metric_logger.update(**{k: v})
        metric_logger.meters['acc1'].update(acc1.item(), n=samples.shape[0])
        metric_logger.meters['acc5'].update(acc5.item(), n=samples.shape[0])

        min_lr = min(pg['lr'] for pg in optimizer.param_groups)
        max_lr = max(pg['lr'] for pg in optimizer.param_groups)
        metric_logger.update(lr=max_lr, min_lr=min_lr)

        if log_writer is not None and (data_iter_step + 1) % update_freq == 0:
            log_writer.update(loss=loss_value,          head='loss', step=global_step)
            log_writer.update(acc1=acc1.item(),         head='perf', step=global_step)
            log_writer.update(lr=max_lr,                head='opt',  step=global_step)
            for k, v in loss_dict.items():
                log_writer.update(**{k: v}, head='loss', step=global_step)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def validation_one_epoch(data_loader, model, device, args=None):
    criterion = nn.CrossEntropyLoss()
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Val:'
    model.eval()

    for batch in metric_logger.log_every(data_loader, 50, header):
        videos = batch[0].to(device, non_blocking=True)
        target = batch[1].to(device, non_blocking=True)

        with torch.cuda.amp.autocast():
            logits, _ = model(videos)

        loss = criterion(logits, target)
        acc1, acc5 = accuracy(logits, target, topk=(1, 5))

        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=videos.shape[0])
        metric_logger.meters['acc5'].update(acc5.item(), n=videos.shape[0])

    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.loss))
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def final_test(data_loader, model, device, file, args=None):
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'
    model.eval()
    final_result = []

    for batch in metric_logger.log_every(data_loader, 100, header):
        videos   = batch[0].to(device, non_blocking=True)
        target   = batch[1].to(device, non_blocking=True)
        ids      = batch[2]
        chunk_nb = batch[3]
        split_nb = batch[4]

        with torch.cuda.amp.autocast():
            logits, _ = model(videos)

        for i in range(logits.size(0)):
            string = "{} {} {} {} {}\n".format(
                ids[i],
                str(logits.data[i].cpu().numpy().tolist()),
                str(int(target[i].cpu().numpy())),
                str(int(chunk_nb[i].cpu().numpy())),
                str(int(split_nb[i].cpu().numpy())),
            )
            final_result.append(string)

        acc1, acc5 = accuracy(logits, target, topk=(1, 5))
        metric_logger.meters['acc1'].update(acc1.item(), n=videos.shape[0])
        metric_logger.meters['acc5'].update(acc5.item(), n=videos.shape[0])

    if not os.path.exists(file):
        os.mknod(file)
    with open(file, 'w') as f:
        f.write("{}, {}\n".format(
            metric_logger.acc1.global_avg, metric_logger.acc5.global_avg))
        for line in final_result:
            f.write(line)

    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f}'
          .format(top1=metric_logger.acc1, top5=metric_logger.acc5))
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def extract_attn_maps(data_loader, model, device, max_samples=None):
    """Run inference and collect slot attention maps for visualization."""
    model.eval()
    all_frame_p, all_frame_e = [], []
    all_attn_p,  all_attn_e  = [], []
    all_labels,  all_preds   = [], []
    n_collected = 0

    for batch in data_loader:
        videos = batch[0].to(device, non_blocking=True)
        target = batch[1]
        B = videos.shape[0]
        T = videos.shape[2]

        with torch.cuda.amp.autocast():
            logits, aux = model(videos)

        preds      = logits.argmax(dim=1).cpu()
        action_idx = aux['action_idx'].cpu()
        scene_idx  = 1 - action_idx

        frame_p = videos[:, :, T // 3,     :, :].cpu()
        frame_e = videos[:, :, 2 * T // 3, :, :].cpu()

        ap = einops_reduce(aux['attn_p'], '(b h) s n -> b s n', 'mean', b=B).cpu()
        ae = einops_reduce(aux['attn_e'], '(b h) s n -> b s n', 'mean', b=B).cpu()
        ap = ap.view(B, 2, 14, 14)
        ae = ae.view(B, 2, 14, 14)

        arange_B = torch.arange(B)
        ap = torch.stack([ap[arange_B, action_idx], ap[arange_B, scene_idx]], dim=1)
        ae = torch.stack([ae[arange_B, action_idx], ae[arange_B, scene_idx]], dim=1)

        all_frame_p.append(frame_p)
        all_frame_e.append(frame_e)
        all_attn_p.append(ap)
        all_attn_e.append(ae)
        all_labels.append(target.cpu())
        all_preds.append(preds)

        n_collected += B
        if max_samples and n_collected >= max_samples:
            break

    return {
        'frame_p': torch.cat(all_frame_p)[:max_samples],
        'frame_e': torch.cat(all_frame_e)[:max_samples],
        'attn_p':  torch.cat(all_attn_p)[:max_samples],
        'attn_e':  torch.cat(all_attn_e)[:max_samples],
        'labels':  torch.cat(all_labels)[:max_samples],
        'preds':   torch.cat(all_preds)[:max_samples],
    }


def _compute_video(lst):
    i, video_id, data, label = lst
    feat = np.mean([np.array(x) for x in data], axis=0)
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
            line     = line.strip()
            name     = line.split('[')[0]
            label    = line.split(']')[1].split(' ')[1]
            chunk_nb = line.split(']')[1].split(' ')[2]
            split_nb = line.split(']')[1].split(' ')[3]
            data     = np.fromstring(
                line.split('[')[1].split(']')[0], dtype=float, sep=',')
            data = scipy_softmax(data)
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
