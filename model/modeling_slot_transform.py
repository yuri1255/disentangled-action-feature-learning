import os
import sys

_OURS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
if _OURS_DIR not in sys.path:
    sys.path.insert(0, _OURS_DIR)

import torch
import torch.nn as nn
import timm
from collections import OrderedDict

from agg_block.agg_block import AggregationBlock


def _load_dino_vit(dino_ckpt_path: str) -> nn.Module:
    model = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=0)
    ckpt = torch.load(dino_ckpt_path, map_location='cpu')
    if isinstance(ckpt, dict) and 'model' in ckpt:
        state_dict = ckpt['model']
    elif isinstance(ckpt, dict) and 'teacher' in ckpt:
        raw = ckpt['teacher']
        state_dict = OrderedDict(
            (k[len('backbone.'):], v) for k, v in raw.items()
            if k.startswith('backbone.')
        )
    else:
        state_dict = ckpt
    msg = model.load_state_dict(state_dict, strict=False)
    print(f'DINO ViT-B/16 loaded from {dino_ckpt_path}: {msg}')
    return model


class DinoSlotTransform(nn.Module):
    """
    Two DINO ViT-B/16 encoders for precondition (frame_p) and effect (frame_e) frames.

    Shared 2-slot AggregationBlock decomposes each frame into:
      - Slot 0 / Slot 1: one becomes the action slot, the other the scene/bg slot.
        Assignment is determined at training time by entropy-based Hungarian matching.

    Final classification: action transformation Wang et al. CVPR 2016.
      logit_i = -||T_i · action_feat_p - action_feat_e||_2
    where T_i ∈ R^(D×D) is a learnable per-class transformation matrix.

    Auxiliary cls_head: Linear(D, num_classes), used ONLY for Hungarian matching cost
    during training. Not used in the final logit.

    During inference: action slot is selected as the slot with the higher maximum
    softmax probability (averaged over both frames), then transformation logits are
    computed using that slot's features.
    """

    D = 768

    def __init__(
        self,
        num_classes: int,
        dino_ckpt: str,
        freeze_encoder: bool = False,
        agg_depth: int = 4,
        agg_weights_tie: bool = False,
        query_type: str = 'learned',
    ):
        super().__init__()
        self.num_classes = num_classes

        self.encoder_p = _load_dino_vit(dino_ckpt)
        self.encoder_e = _load_dino_vit(dino_ckpt)

        # Shared 2-slot attention block (action slot + scene/bg slot)
        self.agg_block = AggregationBlock(
            num_latents=2,
            weight_tie_layers=agg_weights_tie,
            depth=agg_depth,
            query_type=query_type,
        )

        # Auxiliary classification head — used only for Hungarian matching cost.
        # Maps each slot feature to action class logits.
        self.cls_head = nn.Linear(self.D, num_classes)

        # Action transformation matrices T_i ∈ R^(D×D), i = 1..num_classes.
        # Prediction: class i is correct iff T_i maps action_feat_p close to action_feat_e.
        self.T = nn.Parameter(torch.empty(num_classes, self.D, self.D))
        nn.init.xavier_uniform_(self.T.view(num_classes * self.D, self.D))

        if freeze_encoder:
            for p in (list(self.encoder_p.parameters()) +
                      list(self.encoder_e.parameters())):
                p.requires_grad = False

    # ------------------------------------------------------------------
    # Encoding helpers
    # ------------------------------------------------------------------

    def _encode_patches(self, encoder: nn.Module, frame: torch.Tensor) -> torch.Tensor:
        """Run DINO ViT-B/16 internals and return patch tokens (B, N, D).
        Bypasses timm's forward_features() to avoid returning only the CLS token.
        """
        x = encoder.patch_embed(frame)                                        # (B, N, D)
        cls_tok = encoder.cls_token.expand(x.shape[0], -1, -1).to(x.dtype)   # (B, 1, D)
        x = torch.cat((cls_tok, x), dim=1)                                    # (B, 1+N, D)
        x = encoder.pos_drop(x + encoder.pos_embed.to(x.dtype))               # (B, 1+N, D)
        x = encoder.blocks(x)                                                  # (B, 1+N, D)
        x = encoder.norm(x)                                                    # (B, 1+N, D)
        return x[:, 1:, :]  # patch tokens only (B, N, D)

    def _apply_agg(self, encoder: nn.Module, frame: torch.Tensor):
        """Encode one frame and apply shared slot attention.

        Returns:
            slots: (B, 2, D)       — slot features
            attn:  (B*h, 2, N)     — cross-attention map from last AggregationBlock layer
                                     (softmax applied over slot dim; h = num_heads = 4)
        """
        patches = self._encode_patches(encoder, frame)  # (B, N, D)
        slots, attn = self.agg_block(patches)            # (B, 2, D),  (B*h, 2, N)
        return slots, attn

    # ------------------------------------------------------------------
    # Transformation logits
    # ------------------------------------------------------------------

    def compute_distances(
        self, f_p: torch.Tensor, f_e: torch.Tensor
    ) -> torch.Tensor:
        """L2 distances for all action transformation classes.

        D_i = ||T_i · f_p - f_e||_2   for i = 1..num_classes
        (Wang et al. CVPR 2016 — correct class should have minimum distance)

        Args:
            f_p: (B, D) — action slot feature from precondition frame
            f_e: (B, D) — action slot feature from effect frame
        Returns:
            distances: (B, num_classes)  — smaller → more likely (argmin = prediction)
        """
        T = self.T.to(f_p.dtype)                               # (C, D, D)
        f_transformed = torch.einsum('cij,bj->bci', T, f_p)   # (B, C, D)
        f_e_exp = f_e.unsqueeze(1).expand_as(f_transformed)    # (B, C, D)
        return torch.norm(f_transformed - f_e_exp, p=2, dim=-1)  # (B, C)

    # ------------------------------------------------------------------
    # Inference-time slot selection
    # ------------------------------------------------------------------

    def _select_action_slot(
        self,
        slots_head_p: torch.Tensor,  # (B, 2, C)
        slots_head_e: torch.Tensor,  # (B, 2, C)
    ) -> torch.Tensor:
        """Pick the slot with the highest max-class softmax probability,
        averaged over both frames, as the action slot.

        Returns:
            action_idx: (B,)  — 0 or 1
        """
        conf_p = slots_head_p.softmax(dim=-1).max(dim=-1).values  # (B, 2)
        conf_e = slots_head_e.softmax(dim=-1).max(dim=-1).values  # (B, 2)
        return ((conf_p + conf_e) / 2.0).argmax(dim=1)             # (B,)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, video: torch.Tensor):
        """
        Args:
            video: (B, C, T, H, W)
        Returns:
            logits: (B, num_classes)  — transformation-based classification logits
                                        (inference-time slot selection)
            aux: dict —
                slots_p:      (B, 2, D)   slot features, precondition frame
                slots_e:      (B, 2, D)   slot features, effect frame
                slots_head_p: (B, 2, C)   cls_head logits, precondition frame
                slots_head_e: (B, 2, C)   cls_head logits, effect frame
                attn_p:       (B*h, 2, N) cross-attention maps, precondition frame
                attn_e:       (B*h, 2, N) cross-attention maps, effect frame
        """
        T_vid = video.shape[2]
        frame_p = video[:, :, T_vid // 3,     :, :]  # precondition frame
        frame_e = video[:, :, 2 * T_vid // 3, :, :]  # effect frame

        slots_p, attn_p = self._apply_agg(self.encoder_p, frame_p)  # (B,2,D), (B*h,2,N)
        slots_e, attn_e = self._apply_agg(self.encoder_e, frame_e)  # (B,2,D), (B*h,2,N)

        # Auxiliary per-slot classification logits (for Hungarian matching)
        slots_head_p = self.cls_head(slots_p)  # (B, 2, C)
        slots_head_e = self.cls_head(slots_e)  # (B, 2, C)

        # Inference-time: select action slot consistent across both frames
        B = slots_p.shape[0]
        action_idx = self._select_action_slot(slots_head_p, slots_head_e)  # (B,)
        arange_B   = torch.arange(B, device=slots_p.device)

        action_feat_p = slots_p[arange_B, action_idx]  # (B, D)
        action_feat_e = slots_e[arange_B, action_idx]  # (B, D)

        # Return negative distances as "logits" for inference (argmax = argmin distance)
        neg_dist = -self.compute_distances(action_feat_p, action_feat_e)  # (B, C)

        return neg_dist, {
            'slots_p':      slots_p,       # (B, 2, D)
            'slots_e':      slots_e,       # (B, 2, D)
            'slots_head_p': slots_head_p,  # (B, 2, C)
            'slots_head_e': slots_head_e,  # (B, 2, C)
            'attn_p':       attn_p,        # (B*h, 2, N)
            'attn_e':       attn_e,        # (B*h, 2, N)
            'action_idx':   action_idx,    # (B,)  0 or 1
        }
