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
    model = timm.create_model(
        'vit_base_patch16_224',
        pretrained=False,
        num_classes=0,
    )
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


class DinoSlotClassifier(nn.Module):
    """
    Two DINO ViT-B/16 encoders for precondition and effect frames.
    Each frame's patch tokens go through a shared AggregationBlock (2 slots):
      - Slot 0: action slot  → action_cls_head → action CE loss
      - Slot 1: scene slot   → scene_cls_head  → scene CE loss (optional)
    Final action classification:
      cat(action_slot_p, action_slot_e) → classifier → (B, num_classes)
    """

    D = 768

    def __init__(
        self,
        num_classes: int,
        num_scene_classes: int,
        dino_ckpt: str,
        freeze_encoder: bool = False,
        agg_depth: int = 4,
        agg_weights_tie: bool = False,
        query_type: str = 'learned',
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_scene_classes = num_scene_classes

        self.encoder_p = _load_dino_vit(dino_ckpt)
        self.encoder_e = _load_dino_vit(dino_ckpt)

        # Shared slot attention: 2 slots applied per-frame
        self.agg_block = AggregationBlock(
            num_latents=2,
            weight_tie_layers=agg_weights_tie,
            depth=agg_depth,
            query_type=query_type,
        )

        # Scene slot auxiliary classification head
        self.scene_cls_head = nn.Linear(self.D, num_scene_classes)

        # Final classification: action_slot_p || action_slot_e
        self.classifier = nn.Linear(2 * self.D, num_classes)

        if freeze_encoder:
            for p in (list(self.encoder_p.parameters()) +
                      list(self.encoder_e.parameters())):
                p.requires_grad = False

    # ------------------------------------------------------------------

    def _encode_patches(self, encoder: nn.Module, frame: torch.Tensor) -> torch.Tensor:
        """Run DINO ViT and return patch tokens (B, N, D)."""
        x = encoder.patch_embed(frame)
        cls_tok = encoder.cls_token.expand(x.shape[0], -1, -1).to(x.dtype)
        x = torch.cat((cls_tok, x), dim=1)
        x = encoder.pos_drop(x + encoder.pos_embed.to(x.dtype))
        x = encoder.blocks(x)
        x = encoder.norm(x)
        return x[:, 1:, :]  # (B, N, D)

    def _encode_frame(self, encoder: nn.Module, frame: torch.Tensor):
        """Encode one frame → 2 slots + attention sim."""
        patches = self._encode_patches(encoder, frame)  # (B, N, D)
        slots, attn_sim = self.agg_block(patches)        # (B, 2, D)
        return slots, attn_sim

    # ------------------------------------------------------------------

    def forward(self, video: torch.Tensor):
        """
        Args:
            video: (B, C, T, H, W)
        Returns:
            logits:   (B, num_classes)  — final classifier output
            aux:      dict with per-slot logits, slot features, attn maps
        """
        T = video.shape[2]
        frame_p = video[:, :, T // 3,     :, :]   # precondition frame
        frame_e = video[:, :, 2 * T // 3, :, :]   # effect frame

        slots_p, attn_p = self._encode_frame(self.encoder_p, frame_p)  # (B, 2, D)
        slots_e, attn_e = self._encode_frame(self.encoder_e, frame_e)  # (B, 2, D)

        action_slot_p = slots_p[:, 0, :]   # (B, D)
        scene_slot_p  = slots_p[:, 1, :]   # (B, D)
        action_slot_e = slots_e[:, 0, :]   # (B, D)
        scene_slot_e  = slots_e[:, 1, :]   # (B, D)

        # Scene slot auxiliary logits (for scene cls loss)
        scene_logit_p = self.scene_cls_head(scene_slot_p)  # (B, num_scene_classes)
        scene_logit_e = self.scene_cls_head(scene_slot_e)  # (B, num_scene_classes)

        # Final action classification via concatenated action slots
        action_concat = torch.cat([action_slot_p, action_slot_e], dim=1)  # (B, 2*D)
        logits = self.classifier(action_concat)                             # (B, num_classes)

        aux = {
            'scene_logit_p': scene_logit_p,
            'scene_logit_e': scene_logit_e,
            'slots_p':       slots_p,   # (B, 2, D)
            'slots_e':       slots_e,   # (B, 2, D)
            'attn_p':        attn_p,
            'attn_e':        attn_e,
        }
        return logits, aux
