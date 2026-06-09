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


class DinoSlotConcat(nn.Module):
    """
    Two DINO ViT-B/16 encoders for precondition (frame_p) and effect (frame_e) frames.

    Shared 2-slot AggregationBlock decomposes each frame into:
      - Slot 0 / Slot 1: one becomes the action slot, the other the scene/bg slot.

    Heads:
      - cls_head:       Linear(D, num_classes)       — action matching cost + action aux loss
      - scene_head:     Linear(D, num_scene_classes)  — scene matching cost + scene aux loss
                        (only created when num_scene_classes > 0)
      - final_cls_head: Linear(2D, num_classes)       — main classification

    Hungarian matching mode is controlled by SlotConcatLoss (matching_mode arg).

    During inference: action slot selected by highest action confidence (averaged over frames).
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
        num_scene_classes: int = 0,
    ):
        super().__init__()
        self.num_classes       = num_classes
        self.num_scene_classes = num_scene_classes

        self.encoder_p = _load_dino_vit(dino_ckpt)
        self.encoder_e = _load_dino_vit(dino_ckpt)

        self.agg_block = AggregationBlock(
            num_latents=2,
            weight_tie_layers=agg_weights_tie,
            depth=agg_depth,
            query_type=query_type,
        )

        # Action head: Hungarian matching cost + action aux loss
        self.cls_head = nn.Linear(self.D, num_classes)

        # Scene head: Hungarian matching cost + scene aux loss (optional)
        self.scene_head = nn.Linear(self.D, num_scene_classes) if num_scene_classes > 0 else None

        # Main classification head: concat of action slots from both frames
        self.final_cls_head = nn.Linear(2 * self.D, num_classes)

        if freeze_encoder:
            for p in (list(self.encoder_p.parameters()) +
                      list(self.encoder_e.parameters())):
                p.requires_grad = False

    # ------------------------------------------------------------------
    # Encoding helpers
    # ------------------------------------------------------------------

    def _encode_patches(self, encoder: nn.Module, frame: torch.Tensor) -> torch.Tensor:
        """Run DINO ViT-B/16 internals and return patch tokens (B, N, D)."""
        x = encoder.patch_embed(frame)
        cls_tok = encoder.cls_token.expand(x.shape[0], -1, -1).to(x.dtype)
        x = torch.cat((cls_tok, x), dim=1)
        x = encoder.pos_drop(x + encoder.pos_embed.to(x.dtype))
        x = encoder.blocks(x)
        x = encoder.norm(x)
        return x[:, 1:, :]  # patch tokens only (B, N, D)

    def _apply_agg(self, encoder: nn.Module, frame: torch.Tensor):
        """Encode one frame and apply shared slot attention.

        Returns:
            slots: (B, 2, D)
            attn:  (B*h, 2, N)
        """
        patches = self._encode_patches(encoder, frame)
        slots, attn = self.agg_block(patches)
        return slots, attn

    # ------------------------------------------------------------------
    # Inference-time slot selection
    # ------------------------------------------------------------------

    def _select_action_slot(
        self,
        slots_head_p: torch.Tensor,  # (B, 2, C)
        slots_head_e: torch.Tensor,  # (B, 2, C)
    ) -> torch.Tensor:
        """Pick the slot with the highest max-class action softmax probability,
        averaged over both frames.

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
            logits: (B, num_classes)
            aux: dict —
                slots_p, slots_e:             (B, 2, D)
                slots_head_p, slots_head_e:   (B, 2, num_classes)   action logits per slot
                scene_head_p, scene_head_e:   (B, 2, num_scene_classes) or None
                attn_p, attn_e:               (B*h, 2, N)
                action_idx:                   (B,)
        """
        T_vid = video.shape[2]
        frame_p = video[:, :, T_vid // 3,     :, :]
        frame_e = video[:, :, 2 * T_vid // 3, :, :]

        slots_p, attn_p = self._apply_agg(self.encoder_p, frame_p)
        slots_e, attn_e = self._apply_agg(self.encoder_e, frame_e)

        slots_head_p = self.cls_head(slots_p)  # (B, 2, num_classes)
        slots_head_e = self.cls_head(slots_e)

        scene_head_p = self.scene_head(slots_p) if self.scene_head is not None else None
        scene_head_e = self.scene_head(slots_e) if self.scene_head is not None else None

        B = slots_p.shape[0]
        action_idx = self._select_action_slot(slots_head_p, slots_head_e)
        arange_B   = torch.arange(B, device=slots_p.device)

        action_feat_p = slots_p[arange_B, action_idx]  # (B, D)
        action_feat_e = slots_e[arange_B, action_idx]

        feat   = torch.cat([action_feat_p, action_feat_e], dim=-1)  # (B, 2D)
        logits = self.final_cls_head(feat)

        return logits, {
            'slots_p':      slots_p,
            'slots_e':      slots_e,
            'slots_head_p': slots_head_p,
            'slots_head_e': slots_head_e,
            'scene_head_p': scene_head_p,
            'scene_head_e': scene_head_e,
            'attn_p':       attn_p,
            'attn_e':       attn_e,
            'action_idx':   action_idx,
        }
