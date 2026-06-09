import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from einops import reduce


class SlotConcatLoss(nn.Module):
    """
    Training loss for DinoSlotConcat.

    Hungarian matching modes (--matching_mode):
      'action_entropy' (default, original):
         cost[slot, action_role] = -P(target | slot via cls_head)
         cost[slot, scene_role]  = -H(softmax(cls_head(slot))) / log(C)
      'action_scene':
         cost[slot, action_role] = -P(target | slot via cls_head)
         cost[slot, scene_role]  = -max_j P(j | slot via scene_head)
      'action_only':
         action slot = argmax P(target | slot),  scene slot = the other

    Loss terms (all weight-controlled; set weight=0.0 to disable):
      main_loss    (weight: main_loss_weight,    default 1.0)
      action_loss  (weight: action_loss_weight,  default 1.0)
      scene_loss   (weight: scene_loss_weight,   default 0.0; needs scene teacher)
      cosine_loss  (weight: cosine_loss_weight,  default 1.0)
      entropy_loss (weight: entropy_loss_weight, default 1.0 for backward compat)
    """

    def __init__(
        self,
        num_classes: int,
        # matching
        matching_mode: str = 'action_entropy',
        # loss weights (0.0 = disabled)
        main_loss_weight:    float = 1.0,
        action_loss_weight:  float = 1.0,
        scene_loss_weight:   float = 0.0,
        cosine_loss_weight:  float = 1.0,
        entropy_loss_weight: float = 1.0,
        # entropy ramp (used when entropy_loss_weight > 0)
        ramp_epochs: int = 10,
        # backward compat alias
        action_only_matching: bool = False,
    ):
        super().__init__()
        self.num_classes = num_classes

        # resolve matching_mode (action_only_matching is legacy flag)
        if action_only_matching:
            matching_mode = 'action_only'
        assert matching_mode in ('action_entropy', 'action_scene', 'action_only'), \
            f"Unknown matching_mode: {matching_mode}"
        self.matching_mode = matching_mode

        self.main_loss_weight    = main_loss_weight
        self.action_loss_weight  = action_loss_weight
        self.scene_loss_weight   = scene_loss_weight
        self.cosine_loss_weight  = cosine_loss_weight
        self.entropy_loss_weight = entropy_loss_weight
        self.ramp_epochs         = ramp_epochs

        print(f'[SlotConcatLoss] num_classes={num_classes}')
        print(f'[SlotConcatLoss] matching_mode={self.matching_mode}')
        print(f'[SlotConcatLoss] main_loss_weight={main_loss_weight}')
        print(f'[SlotConcatLoss] action_loss_weight={action_loss_weight}')
        print(f'[SlotConcatLoss] scene_loss_weight={scene_loss_weight}')
        print(f'[SlotConcatLoss] cosine_loss_weight={cosine_loss_weight}')
        print(f'[SlotConcatLoss] entropy_loss_weight={entropy_loss_weight}')

    # ------------------------------------------------------------------
    # Hungarian matching
    # ------------------------------------------------------------------

    def _hungarian_match(
        self,
        sh_flat:       torch.Tensor,          # (B*2, num_classes)  action head
        target:        torch.Tensor,          # (B,)
        B:             int,
        scene_sh_flat: torch.Tensor = None,   # (B*2, num_scene_classes) or None
    ):
        """Return list of (row_tensor, col_tensor) per sample.
        col=0 → action slot, col=1 → scene/background slot.
        """
        num_latent   = 2
        act_sfmax    = sh_flat.float().softmax(-1)   # (B*2, C_action)
        all_indices  = []

        if self.matching_mode == 'action_only':
            for i in range(B):
                s = slice(i * num_latent, (i + 1) * num_latent)
                cost_a = -act_sfmax[s, target[i]]
                row_ind, _ = linear_sum_assignment(cost_a.detach().cpu().unsqueeze(-1))
                act_s = int(row_ind[0])
                all_indices.append((
                    torch.tensor([act_s, 1 - act_s], dtype=torch.long),
                    torch.tensor([0,     1],          dtype=torch.long),
                ))

        elif self.matching_mode == 'action_scene' and scene_sh_flat is not None:
            scene_sfmax = scene_sh_flat.float().softmax(-1)   # (B*2, C_scene)
            for i in range(B):
                s = slice(i * num_latent, (i + 1) * num_latent)
                cost_a = -act_sfmax[s, target[i]]                     # (2,)
                cost_s = -scene_sfmax[s].max(dim=-1).values            # (2,)
                cost_m = torch.stack([cost_a, cost_s], dim=1)          # (2, 2)
                cost_m = torch.nan_to_num(cost_m, nan=0.0, posinf=1e4, neginf=-1e4)
                rows, cols = linear_sum_assignment(cost_m.detach().cpu())
                all_indices.append((
                    torch.as_tensor(rows, dtype=torch.long),
                    torch.as_tensor(cols, dtype=torch.long),
                ))

        else:  # 'action_entropy'  (or 'action_scene' without scene head)
            log_C    = math.log(self.num_classes)
            raw_ent  = -(act_sfmax * (act_sfmax + 1e-8).log()).sum(-1)
            ent_norm = raw_ent / log_C
            for i in range(B):
                s = slice(i * num_latent, (i + 1) * num_latent)
                cost_a = -act_sfmax[s, target[i]]
                cost_b = -ent_norm[s]
                cost_m = torch.stack([cost_a, cost_b], dim=1)          # (2, 2)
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
        normed = F.normalize(slots, p=2, dim=-1)
        sim    = torch.bmm(normed, normed.transpose(1, 2))
        eye    = torch.eye(2, device=slots.device).unsqueeze(0)
        sim    = sim * (1.0 - eye)
        return (F.relu(sim).sum(dim=(1, 2)) / 2).mean()

    def _per_frame_losses(
        self,
        sh_flat:       torch.Tensor,          # (B*2, num_classes)
        scene_sh_flat: torch.Tensor,          # (B*2, num_scene_classes) or None
        attn:          torch.Tensor,          # (B, 2, N)
        slots:         torch.Tensor,          # (B, 2, D)
        indices,
        target:        torch.Tensor,          # (B,) action labels
        scene_target:  torch.Tensor,          # (B,) scene labels or None
        log_N:         float,
    ):
        """Compute per-frame losses and collect matched action slot features.

        Returns:
            action_loss_sum:  scalar
            scene_loss_sum:   scalar
            entropy_loss_sum: scalar
            matched_slots:    list of (D,) tensors
        """
        B = target.shape[0]
        device = target.device
        action_loss_sum  = torch.tensor(0.0, device=device, dtype=torch.float32)
        scene_loss_sum   = torch.tensor(0.0, device=device, dtype=torch.float32)
        entropy_loss_sum = torch.tensor(0.0, device=device, dtype=torch.float32)
        matched_slots    = []

        for b_idx, (s_inds, l_inds) in enumerate(indices):
            for s_idx, l_idx in zip(s_inds.tolist(), l_inds.tolist()):
                flat_idx = b_idx * 2 + s_idx
                if l_idx == 0:  # action slot
                    if self.action_loss_weight > 0:
                        action_loss_sum = action_loss_sum + F.cross_entropy(
                            sh_flat[flat_idx].unsqueeze(0),
                            target[b_idx].unsqueeze(0),
                        )
                    if self.entropy_loss_weight > 0:
                        ap = F.softmax(attn[b_idx, s_idx].float(), dim=-1)
                        H  = -(ap * (ap + 1e-8).log()).sum()
                        entropy_loss_sum = entropy_loss_sum + H
                    matched_slots.append(slots[b_idx, s_idx])

                else:  # scene / background slot
                    if self.scene_loss_weight > 0 and scene_sh_flat is not None and scene_target is not None:
                        scene_loss_sum = scene_loss_sum + F.cross_entropy(
                            scene_sh_flat[flat_idx].unsqueeze(0),
                            scene_target[b_idx].unsqueeze(0),
                        )
                    if self.entropy_loss_weight > 0:
                        ap = F.softmax(attn[b_idx, s_idx].float(), dim=-1)
                        H  = -(ap * (ap + 1e-8).log()).sum()
                        entropy_loss_sum = entropy_loss_sum + (log_N - H)

        return action_loss_sum, scene_loss_sum, entropy_loss_sum, matched_slots

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        model,
        logits:        torch.Tensor,          # inference-time logits (not used in loss)
        aux:           dict,
        target:        torch.Tensor,          # (B,) int64 action labels
        scene_target:  torch.Tensor = None,   # (B,) int64 scene labels or None
        current_epoch: int = 0,
    ):
        """
        Returns:
            total_loss:   scalar
            train_logits: (B, C) — CE logits using matched action slots
            loss_dict:    dict of per-term scalars for logging
        """
        device = target.device
        dtype  = next(model.parameters()).dtype
        B      = target.shape[0]

        attn_p = reduce(aux['attn_p'], '(b h) s n -> b s n', 'mean', b=B)
        attn_e = reduce(aux['attn_e'], '(b h) s n -> b s n', 'mean', b=B)

        N     = attn_p.shape[-1]
        log_N = math.log(N)

        entropy_ramp = min(1.0, current_epoch / max(self.ramp_epochs, 1))

        sh_p = aux['slots_head_p'].view(B * 2, -1)   # (B*2, num_classes)
        sh_e = aux['slots_head_e'].view(B * 2, -1)

        # scene head logits: None if model has no scene_head
        sch_p = aux['scene_head_p'].view(B * 2, -1) if aux['scene_head_p'] is not None else None
        sch_e = aux['scene_head_e'].view(B * 2, -1) if aux['scene_head_e'] is not None else None

        indices_p = self._hungarian_match(sh_p, target, B, scene_sh_flat=sch_p)
        indices_e = self._hungarian_match(sh_e, target, B, scene_sh_flat=sch_e)

        action_p, scene_p, entropy_p, act_slots_p = self._per_frame_losses(
            sh_p, sch_p, attn_p, aux['slots_p'], indices_p, target, scene_target, log_N)
        action_e, scene_e, entropy_e, act_slots_e = self._per_frame_losses(
            sh_e, sch_e, attn_e, aux['slots_e'], indices_e, target, scene_target, log_N)

        action_loss  = (action_p  + action_e)  / (2 * B) * self.action_loss_weight
        scene_loss   = (scene_p   + scene_e)   / (2 * B) * self.scene_loss_weight
        entropy_loss = (entropy_p + entropy_e) / (2 * B) * self.entropy_loss_weight * entropy_ramp

        # Main classification loss: concat matched action slots → final_cls_head
        f_p = torch.stack(act_slots_p)               # (B, D)
        f_e = torch.stack(act_slots_e)
        feat         = torch.cat([f_p, f_e], dim=-1) # (B, 2D)
        train_logits = model.final_cls_head(feat)     # (B, C)
        main_loss    = F.cross_entropy(train_logits, target) * self.main_loss_weight

        cosine_loss = (
            self._cosine_diversity_loss(aux['slots_p']) +
            self._cosine_diversity_loss(aux['slots_e'])
        ) / 2.0 * self.cosine_loss_weight

        total_loss = main_loss + action_loss + scene_loss + entropy_loss.to(dtype) + cosine_loss

        loss_dict = {
            'main_loss':    main_loss.item(),
            'action_loss':  action_loss.item(),
            'scene_loss':   scene_loss.item() if isinstance(scene_loss, torch.Tensor) else scene_loss,
            'entropy_loss': entropy_loss.item(),
            'cosine_loss':  cosine_loss.item(),
        }
        return total_loss, train_logits, loss_dict
