import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from einops import reduce

from loss.hinge_loss import HingeLoss


class SlotTransformLoss(nn.Module):
    """
    Training loss for DinoSlotTransform.

    Design (follows DEVIAS use_entropy=True / no scene class / no AMD):

    1. Entropy-based Hungarian matching (per frame, per sample):
         cost_action[slot] = -softmax(cls_head(slot))[target]
         cost_bg[slot]     = -H(cls_head(slot)) / log(C)  (higher entropy → lower cost)
         Hungarian assignment: action slot ↔ col-0, bg slot ↔ col-1.

    2. Action transformation loss (main) — Wang et al. CVPR 2016:
         D_i = ||T_i · matched_action_feat_p - matched_action_feat_e||_2
         transform_loss = Σ_{j≠y} max(0, m + D_y - D_j)   (Hinge/ranking loss)

    3. Auxiliary action CE loss on matched action slots (both frames).

    4. Entropy regularisation on slot attention maps (both frames):
         action slot:  +H(attn)         → minimise → focused spatial attention
         bg slot:      +(log_N - H(attn)) → minimise → broad spatial attention

    5. Cosine diversity loss between the two slots (both frames).

    Total = transform_loss + action_loss + entropy_loss + cosine_loss
    """

    def __init__(
        self,
        num_classes: int,
        margin: float = 1.0,
        entropy_loss_weight: float = 1.0,
        ramp_epochs: int = 10,
        action_only_matching: bool = False,
    ):
        super().__init__()
        self.num_classes          = num_classes
        self.hinge_loss           = HingeLoss(margin=margin)
        self.entropy_loss_weight  = entropy_loss_weight
        self.ramp_epochs          = ramp_epochs
        self.action_only_matching = action_only_matching

        print(f'[SlotTransformLoss] num_classes={num_classes}, margin={margin}')
        print(f'[SlotTransformLoss] entropy_loss_weight={entropy_loss_weight}')
        print(f'[SlotTransformLoss] ramp_epochs={ramp_epochs}')
        print(f'[SlotTransformLoss] action_only_matching={action_only_matching}')

    # ------------------------------------------------------------------
    # Hungarian matching
    # ------------------------------------------------------------------

    def _hungarian_match(
        self,
        sh_flat: torch.Tensor,  # (B*2, C) — raw cls_head logits
        target: torch.Tensor,   # (B,)
        B: int,
    ):
        """Return list of (row_tensor, col_tensor) per sample.
        col=0 → action slot, col=1 → background slot.
        """
        num_latent = 2
        sfmax_f32  = sh_flat.float().softmax(-1)  # (B*2, C)
        all_indices = []

        if self.action_only_matching:
            # Match only on action score; background slot is whatever is left.
            for i in range(B):
                cost_a = -sfmax_f32[i * num_latent:(i + 1) * num_latent, target[i]]
                row_ind, _ = linear_sum_assignment(cost_a.detach().cpu().unsqueeze(-1))
                act_s = int(row_ind[0])
                bg_s  = 1 - act_s
                all_indices.append((
                    torch.tensor([act_s, bg_s], dtype=torch.long),
                    torch.tensor([0,    1],    dtype=torch.long),
                ))
        else:
            # Full 2×2 Hungarian: action score vs. normalised entropy.
            log_C     = math.log(self.num_classes)
            raw_ent   = -(sfmax_f32 * (sfmax_f32 + 1e-8).log()).sum(-1)  # (B*2,)
            ent_norm  = raw_ent / log_C                                    # (B*2,) in [0,1]

            for i in range(B):
                cost_a = -sfmax_f32[i * num_latent:(i + 1) * num_latent, target[i]]
                cost_b = -ent_norm[i * num_latent:(i + 1) * num_latent]
                cost_m = torch.stack([cost_a, cost_b], dim=1)  # (2, 2)
                cost_m = torch.nan_to_num(cost_m, nan=0.0, posinf=1e4, neginf=-1e4)
                rows, cols = linear_sum_assignment(cost_m.detach().cpu())
                all_indices.append((
                    torch.as_tensor(rows, dtype=torch.long),
                    torch.as_tensor(cols, dtype=torch.long),
                ))

        return all_indices

    # ------------------------------------------------------------------
    # Per-frame loss helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cosine_diversity_loss(slots: torch.Tensor) -> torch.Tensor:
        """Penalise cosine similarity between the 2 slots.  slots: (B, 2, D)"""
        normed = F.normalize(slots, p=2, dim=-1)                    # (B, 2, D)
        sim    = torch.bmm(normed, normed.transpose(1, 2))           # (B, 2, 2)
        eye    = torch.eye(2, device=slots.device).unsqueeze(0)
        sim    = sim * (1.0 - eye)                                   # zero diagonal
        return (F.relu(sim).sum(dim=(1, 2)) / 2).mean()

    def _per_frame_losses(
        self,
        sh_flat:  torch.Tensor,  # (B*2, C)
        attn:     torch.Tensor,  # (B, 2, N)  — already head-averaged
        slots:    torch.Tensor,  # (B, 2, D)
        indices,                 # list of (row_t, col_t) per sample
        target:   torch.Tensor,  # (B,)
        log_N:    float,
    ):
        """Compute per-frame action CE loss, entropy regularisation, and collect
        matched action slot features.

        Returns:
            action_loss_sum: scalar (not yet divided by B)
            entropy_loss_sum: scalar (not yet divided by B)
            matched_slots: list of (D,) tensors, one per sample
        """
        B = target.shape[0]
        action_loss_sum  = torch.tensor(0.0, device=target.device, dtype=torch.float32)
        entropy_loss_sum = torch.tensor(0.0, device=target.device, dtype=torch.float32)
        matched_slots    = []

        for b_idx, (s_inds, l_inds) in enumerate(indices):
            for s_idx, l_idx in zip(s_inds.tolist(), l_inds.tolist()):
                if l_idx == 0:  # ── action slot ────────────────────────────
                    action_loss_sum = action_loss_sum + F.cross_entropy(
                        sh_flat[b_idx * 2 + s_idx].unsqueeze(0),
                        target[b_idx].unsqueeze(0),
                    )
                    # Entropy of attention over patches: minimise → focused
                    ap = F.softmax(attn[b_idx, s_idx].float(), dim=-1)
                    H  = -(ap * (ap + 1e-8).log()).sum()
                    entropy_loss_sum = entropy_loss_sum + H
                    matched_slots.append(slots[b_idx, s_idx])  # keep grad

                else:  # ── background slot ──────────────────────────────────
                    # Entropy of attention over patches: maximise → broad
                    ap = F.softmax(attn[b_idx, s_idx].float(), dim=-1)
                    H  = -(ap * (ap + 1e-8).log()).sum()
                    entropy_loss_sum = entropy_loss_sum + (log_N - H)

        return action_loss_sum, entropy_loss_sum, matched_slots

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        model:         nn.Module,
        logits:        torch.Tensor,  # inference-time logits (not used here)
        aux:           dict,
        target:        torch.Tensor,  # (B,) int64
        current_epoch: int = 0,
    ):
        """
        Args:
            model:   DinoSlotTransform (model_without_ddp; provides .compute_transform_logits)
            logits:  (B, C) inference logits from model.forward() — unused in loss,
                     kept for API symmetry with other engines.
            aux:     dict produced by DinoSlotTransform.forward()
            target:  (B,) action class indices
            current_epoch: for entropy ramp scheduling

        Returns:
            total_loss:  scalar
            train_logits: (B, C) — transformation logits using matched action slots
            loss_dict:   dict of per-term scalars for logging
        """
        device = target.device
        dtype  = next(model.parameters()).dtype
        B      = target.shape[0]

        # ── Average cross-attention over heads: (B*h, 2, N) → (B, 2, N) ─────
        attn_p = reduce(aux['attn_p'], '(b h) s n -> b s n', 'mean', b=B)
        attn_e = reduce(aux['attn_e'], '(b h) s n -> b s n', 'mean', b=B)

        N     = attn_p.shape[-1]
        log_N = math.log(N)

        # Entropy ramp: 0 → 1 over ramp_epochs, then fixed at 1
        entropy_ramp = min(1.0, current_epoch / max(self.ramp_epochs, 1))

        # ── Flatten per-slot cls logits for matching ──────────────────────────
        sh_p = aux['slots_head_p'].view(B * 2, -1)  # (B*2, C)
        sh_e = aux['slots_head_e'].view(B * 2, -1)  # (B*2, C)

        # ── Hungarian matching (entropy-based, per frame) ─────────────────────
        indices_p = self._hungarian_match(sh_p, target, B)
        indices_e = self._hungarian_match(sh_e, target, B)

        # ── Per-frame action CE + entropy reg ────────────────────────────────
        action_p, entropy_p, act_slots_p = self._per_frame_losses(
            sh_p, attn_p, aux['slots_p'], indices_p, target, log_N)
        action_e, entropy_e, act_slots_e = self._per_frame_losses(
            sh_e, attn_e, aux['slots_e'], indices_e, target, log_N)

        # Normalise: 2 frames × B samples
        action_loss  = (action_p  + action_e)  / (2 * B)
        entropy_loss = (entropy_p + entropy_e) / (2 * B) * entropy_ramp * self.entropy_loss_weight

        # ── Action transformation loss (main) — Wang et al. CVPR 2016 ───────────
        # Use matched action slots (determined by Hungarian matching, not inference selection)
        f_p = torch.stack(act_slots_p)  # (B, D) — gradients flow through slots_p
        f_e = torch.stack(act_slots_e)  # (B, D)
        # D_i = ||T_i · f_p - f_e||_2   (B, C) — positive distances
        train_distances = model.compute_distances(f_p, f_e)
        # Hinge loss: Σ_{j≠y} max(0, m + D_y - D_j)
        transform_loss = self.hinge_loss(train_distances, target)

        # ── Cosine diversity loss ─────────────────────────────────────────────
        cosine_loss = (
            self._cosine_diversity_loss(aux['slots_p']) +
            self._cosine_diversity_loss(aux['slots_e'])
        ) / 2.0

        # ── Total ─────────────────────────────────────────────────────────────
        total_loss = transform_loss + action_loss + entropy_loss.to(dtype) + cosine_loss

        loss_dict = {
            'transform_loss': transform_loss.item(),
            'action_loss':    action_loss.item(),
            'entropy_loss':   entropy_loss.item(),
            'cosine_loss':    cosine_loss.item(),
        }
        # Return negative distances as "logits" (argmax = argmin distance = paper prediction)
        return total_loss, -train_distances, loss_dict
