"""
DinoSlotTransform slot attention map visualizer.

Reads attn_maps_best.pt saved at the end of run_slot_transform.py and produces
one PNG per sample.

Saved file format:
    frame_p : (N, C, H, W)   precondition frames (ImageNet-normalised)
    frame_e : (N, C, H, W)   effect frames
    attn_p  : (N, 2, 14, 14) [action=0, scene=1] head-averaged attention for frame_p
    attn_e  : (N, 2, 14, 14) [action=0, scene=1] head-averaged attention for frame_e
    labels  : (N,)           ground-truth class indices
    preds   : (N,)           predicted class indices

Layout per PNG (3 rows × 2 cols):
    Row 0 : original frames             (Precondition | Effect)
    Row 1 : Action Slot attention map
    Row 2 : Scene  Slot attention map

Usage:
    python visualize_slot_attn.py \\
        --attn_path result/dino_slot_transform/OUT/attn_maps_best.pt \\
        --output_dir vis_slot_attn \\
        --num_samples 32

    # overlay attention on frame instead of pure heatmap:
    python visualize_slot_attn.py --attn_path ... --overlay

    # show raw 14x14 tokens without upsampling:
    python visualize_slot_attn.py --attn_path ... --no_upsample
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def denormalize(frame: torch.Tensor, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """(C, H, W) normalised tensor → (H, W, 3) float32 in [0, 1]"""
    img = frame.permute(1, 2, 0).float().numpy()
    return np.clip(img * std + mean, 0.0, 1.0)


def upsample_attn(attn_hw: torch.Tensor, size: tuple) -> np.ndarray:
    """(H_t, W_t) raw attention → (H, W) min-max-normalised float32"""
    a = attn_hw.float()
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    return F.interpolate(
        a.unsqueeze(0).unsqueeze(0), size=size,
        mode='bilinear', align_corners=False,
    ).squeeze().numpy()


def make_overlay(frame: np.ndarray, attn_hw: torch.Tensor,
                 alpha: float = 0.55, cmap: str = 'jet') -> np.ndarray:
    """Blend upsampled attention heatmap onto the original frame."""
    H, W = frame.shape[:2]
    a_up = upsample_attn(attn_hw, (H, W))
    heat = plt.get_cmap(cmap)(a_up)[..., :3].astype(np.float32)
    return np.clip((1 - alpha) * frame + alpha * heat, 0.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='Visualize DinoSlotTransform slot attention maps')
    p.add_argument('--attn_path',   required=True,
                   help='Path to attn_maps_best.pt saved during training')
    p.add_argument('--output_dir',  default='vis_slot_attn',
                   help='Directory to write PNG images (default: vis_slot_attn)')
    p.add_argument('--num_samples', type=int, default=None,
                   help='Number of samples to visualise; all if not set')
    p.add_argument('--label_file',  default=None,
                   help='Text file with one class name per line (optional)')
    p.add_argument('--overlay',     action='store_true', default=False,
                   help='Overlay attention on original frame (default: pure heatmap)')
    p.add_argument('--upsample',    action='store_true',  default=True,
                   help='Upsample 14×14 attention to frame size (default: on)')
    p.add_argument('--no_upsample', action='store_false', dest='upsample',
                   help='Show raw 14×14 attention tokens without upsampling')
    p.add_argument('--alpha',  type=float, default=0.55,
                   help='Heatmap opacity when using --overlay (default: 0.55)')
    p.add_argument('--cmap',   default='viridis',
                   help='Matplotlib colormap (default: viridis)')
    p.add_argument('--mean', type=float, nargs=3, default=[0.485, 0.456, 0.406])
    p.add_argument('--std',  type=float, nargs=3, default=[0.229, 0.224, 0.225])
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    mean = np.array(args.mean, dtype=np.float32)
    std  = np.array(args.std,  dtype=np.float32)

    print(f'Loading: {args.attn_path}')
    data    = torch.load(args.attn_path, map_location='cpu')
    frame_p = data['frame_p']   # (N, C, H, W)
    frame_e = data['frame_e']   # (N, C, H, W)
    attn_p  = data['attn_p']    # (N, 2, 14, 14)  slot 0=action, slot 1=scene
    attn_e  = data['attn_e']    # (N, 2, 14, 14)
    labels  = data['labels']    # (N,)
    preds   = data['preds']     # (N,)

    N_total = len(labels)
    N = min(N_total, args.num_samples) if args.num_samples else N_total
    H, W = frame_p.shape[2], frame_p.shape[3]
    H_t, W_t = attn_p.shape[2], attn_p.shape[3]
    attn_size = (H, W) if args.upsample else (H_t, W_t)

    n_correct = sum(int(labels[i]) == int(preds[i]) for i in range(N))
    print(f'  samples      : {N}')
    print(f'  frame shape  : {tuple(frame_p.shape[1:])}')
    print(f'  attn shape   : (N, 2, {H_t}, {W_t})')
    print(f'  accuracy     : {n_correct}/{N} = {n_correct/N:.1%}')

    class_names = None
    if args.label_file and os.path.exists(args.label_file):
        with open(args.label_file) as f:
            class_names = [line.strip() for line in f if line.strip()]
        print(f'  class names  : {len(class_names)} loaded')

    def cls_name(idx):
        if class_names and 0 <= idx < len(class_names):
            return class_names[idx]
        return str(idx)

    col_titles  = ['Precondition (p)', 'Effect (e)']
    slot_labels = ['Action Slot', 'Scene Slot']

    print(f'\nGenerating {N} grid visualisations ...\n')

    for i in range(N):
        gt, pr = int(labels[i]), int(preds[i])
        tag    = 'correct' if gt == pr else 'wrong'
        tick   = '✓' if gt == pr else '✗'

        fp = denormalize(frame_p[i], mean, std)   # (H, W, 3)
        fe = denormalize(frame_e[i], mean, std)

        n_rows, n_cols = 3, 2
        cell = 2.8
        fig = plt.figure(figsize=(n_cols * cell, n_rows * cell + 0.5))
        gs  = gridspec.GridSpec(
            n_rows, n_cols,
            hspace=0.05, wspace=0.03,
            top=0.88, bottom=0.02, left=0.10, right=0.96,
        )
        fig.suptitle(
            f'GT: {cls_name(gt)}   Pred: {cls_name(pr)} {tick}',
            fontsize=10, fontweight='bold',
        )

        frames      = [fp, fe]
        attn_frames = [attn_p[i], attn_e[i]]   # each (2, 14, 14)

        im = None
        for col in range(n_cols):
            frame      = frames[col]
            attn_frame = attn_frames[col]   # (2, 14, 14)

            # Row 0: original frame
            ax = fig.add_subplot(gs[0, col])
            ax.imshow(frame)
            ax.set_title(col_titles[col], fontsize=8)
            if col == 0:
                ax.set_ylabel('Original', fontsize=8, labelpad=4)
            ax.axis('off')

            # Rows 1-2: slot attention (action then scene)
            for slot in range(2):
                ax = fig.add_subplot(gs[slot + 1, col])
                if args.overlay:
                    img = make_overlay(frame, attn_frame[slot], args.alpha, args.cmap)
                    ax.imshow(img)
                else:
                    a  = upsample_attn(attn_frame[slot], attn_size)
                    im = ax.imshow(a, cmap=args.cmap, vmin=0, vmax=1,
                                   interpolation='nearest')
                if col == 0:
                    ax.set_ylabel(slot_labels[slot], fontsize=8, labelpad=4)
                ax.axis('off')

        # Shared colorbar (pure heatmap mode only)
        if not args.overlay and im is not None:
            cbar_ax = fig.add_axes([0.97, 0.10, 0.015, 0.55])
            fig.colorbar(im, cax=cbar_ax)
            cbar_ax.tick_params(labelsize=6)

        fname = f'grid_{i:03d}_label{gt}_pred{pr}_{tag}.png'
        fig.savefig(os.path.join(args.output_dir, fname), dpi=130, bbox_inches='tight')
        plt.close(fig)
        print(f'  [{i+1:3d}/{N}] {fname}')

    print(f'\nDone. Images saved to: {args.output_dir}/')


if __name__ == '__main__':
    main()
