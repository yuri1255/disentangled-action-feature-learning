"""
DEVIAS-style attention grid visualizer for slot_matrix output.

Layout per PNG (one file per sample):
    Row 0 : original frames      (probe | exemplar)
    Row 1 : Slot 0 attention map (viridis heatmap)
    Row 2 : Slot 1 attention map (viridis heatmap)

Output: vis_slot_matrix/grid_000_label0_pred0_correct.png  ...
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

PT_PATH    = "result/dino_slot_matrix/OUT/attn_maps_best.pt"
OUTPUT_DIR = Path("result/dino_slot_matrix/OUT/vis_slot_matrix")

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

COL_LABELS  = ['Probe', 'Exemplar']
ROW_LABELS  = ['Original', 'Slot 0', 'Slot 1']
CMAP        = 'viridis'
CELL_SIZE   = 2.4   # inches per cell


def denorm(tensor):
    """CHW float tensor → HWC float [0,1]."""
    img = tensor.permute(1, 2, 0).float().numpy()
    return np.clip(img * STD + MEAN, 0.0, 1.0)


def upsample_attn(attn_hw, size):
    """(H_t, W_t) tensor → (size[0], size[1]) normalized numpy array."""
    a = attn_hw.float()
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    return F.interpolate(
        a.unsqueeze(0).unsqueeze(0), size=size,
        mode='bilinear', align_corners=False,
    ).squeeze().numpy()


def save_sample(idx, data, out_dir):
    label = int(data['labels'][idx])
    pred  = int(data['preds'][idx])
    tag   = 'correct' if label == pred else 'wrong'
    tick  = '✓' if label == pred else '✗'

    img_p = denorm(data['frame_p'][idx])   # (H, W, 3)
    img_e = denorm(data['frame_e'][idx])
    H, W  = img_p.shape[:2]
    size  = (H, W)

    # attn: (2, 14, 14)
    attn_p = data['attn_p'][idx]
    attn_e = data['attn_e'][idx]

    n_rows, n_cols = 3, 2
    fig = plt.figure(figsize=(n_cols * CELL_SIZE, n_rows * CELL_SIZE + 0.5))
    gs  = gridspec.GridSpec(
        n_rows, n_cols,
        hspace=0.05, wspace=0.03,
        top=0.90, bottom=0.02, left=0.10, right=0.97,
    )
    fig.suptitle(f'GT: {label}   Pred: {pred} {tick}', fontsize=10, fontweight='bold')

    frames = [img_p, img_e]
    attns  = [attn_p, attn_e]

    for col in range(2):
        # Row 0: original image
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(frames[col])
        ax.set_title(COL_LABELS[col], fontsize=8)
        if col == 0:
            ax.set_ylabel(ROW_LABELS[0], fontsize=8, labelpad=4)
        ax.axis('off')

        # Rows 1-2: slot heatmaps
        for slot in range(2):
            ax = fig.add_subplot(gs[slot + 1, col])
            a  = upsample_attn(attns[col][slot], size)
            im = ax.imshow(a, cmap=CMAP, vmin=0, vmax=1, interpolation='nearest')
            if col == 0:
                ax.set_ylabel(ROW_LABELS[slot + 1], fontsize=8, labelpad=4)
            ax.axis('off')

    # shared colorbar
    cbar_ax = fig.add_axes([0.98, 0.10, 0.015, 0.55])
    fig.colorbar(im, cax=cbar_ax)
    cbar_ax.tick_params(labelsize=6)

    fname = f'grid_{idx:03d}_label{label}_pred{pred}_{tag}.png'
    fig.savefig(out_dir / fname, dpi=130, bbox_inches='tight')
    plt.close(fig)
    return fname


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = torch.load(PT_PATH, map_location='cpu')
    N = len(data['labels'])

    n_correct = (data['labels'] == data['preds']).sum().item()
    print(f"Loaded {N} samples  (acc: {n_correct}/{N} = {n_correct/N:.1%})")
    print(f"Saving to: {OUTPUT_DIR}/\n")

    for i in range(N):
        fname = save_sample(i, data, OUTPUT_DIR)
        print(f"  [{i+1:3d}/{N}] {fname}")

    print(f"\nDone.")


if __name__ == '__main__':
    main()
