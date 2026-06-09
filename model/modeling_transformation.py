import torch
import torch.nn as nn
import timm
from collections import OrderedDict


def _load_dino_vit(dino_ckpt_path: str) -> nn.Module:
    """
    Build a timm vit_base_patch16_224 and load DINO ViT-B/16 weights from
    a raw .pth checkpoint (keys: cls_token, patch_embed.proj.weight, blocks.*).
    """
    model = timm.create_model(
        'vit_base_patch16_224',
        pretrained=False,
        num_classes=0,  # remove classification head
    )
    ckpt = torch.load(dino_ckpt_path, map_location='cpu')
    # The .pth may be a plain state dict or wrapped (e.g. {'model': ...})
    if isinstance(ckpt, dict) and 'model' in ckpt:
        state_dict = ckpt['model']
    elif isinstance(ckpt, dict) and 'teacher' in ckpt:
        # Some DINO checkpoints store weights under 'teacher' with 'backbone.' prefix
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


class DualEncoderTransformation(nn.Module):
    """
    Two independent DINO ViT-B/16 encoders for precondition and effect frames.
    n learnable transformation matrices T_i ∈ R^(d×d) implement
    Wang et al. "Actions as Transformations" (CVPR 2016).

    Extension point for slot attention:
      - encode_frame() returns both CLS token and patch tokens
      - apply_slot_attention() is an identity in Phase 1; override in Phase 2
        to plug in AggregationBlock over patch token sequences
    """

    D = 768  # ViT-B/16 hidden dim

    def __init__(self, num_classes: int, dino_ckpt: str,
                 freeze_encoder: bool = False):
        super().__init__()
        self.encoder_p = _load_dino_vit(dino_ckpt)
        self.encoder_e = _load_dino_vit(dino_ckpt)
        self.d = self.D
        self.num_classes = num_classes

        # Learnable transformation matrices {T_1, ..., T_n}, T_i ∈ R^(d×d)
        self.T = nn.Parameter(torch.empty(num_classes, self.d, self.d))
        nn.init.xavier_uniform_(self.T.view(num_classes * self.d, self.d))

        if freeze_encoder:
            for p in list(self.encoder_p.parameters()) + \
                     list(self.encoder_e.parameters()):
                p.requires_grad = False

    # ------------------------------------------------------------------
    # Encoding helpers
    # ------------------------------------------------------------------

    def encode_frame(self, encoder: nn.Module, frame: torch.Tensor):
        """
        Full forward through ViT internals to obtain both CLS and patch tokens.
        timm 0.4.x forward_features() returns only the CLS token, so we bypass
        it and manually forward through patch_embed → pos_embed → blocks → norm.

        Args:
            frame: (B, 3, H, W)
        Returns:
            cls:     (B, d)      – CLS token
            patches: (B, N, d)   – patch tokens (N=196 for 224²/16²)
        """
        x = encoder.patch_embed(frame)                                      # (B, N, d)
        # Cast float32 params to match x dtype for AMP compatibility
        cls_tok = encoder.cls_token.expand(x.shape[0], -1, -1).to(x.dtype) # (B, 1, d)
        x = torch.cat((cls_tok, x), dim=1)                                  # (B, 1+N, d)
        x = encoder.pos_drop(x + encoder.pos_embed.to(x.dtype))             # (B, 1+N, d)
        x = encoder.blocks(x)                                               # (B, 1+N, d)
        x = encoder.norm(x)                                                 # (B, 1+N, d)
        cls     = x[:, 0, :]   # (B, d)
        patches = x[:, 1:, :]  # (B, N, d)
        return cls, patches

    # ------------------------------------------------------------------
    # Slot attention extension point
    # ------------------------------------------------------------------

    def apply_slot_attention(self, f_p_cls, f_p_patches, f_e_cls, f_e_patches):
        """
        Phase 1: identity — returns CLS tokens directly.
        Phase 2: override to apply AggregationBlock over patch sequences and
                 return action/scene slots + slot_info dict for loss.

        Returns:
            f_p:       (B, d)
            f_e:       (B, d)
            slot_info: dict  – empty in Phase 1
        """
        return f_p_cls, f_e_cls, {}

    # ------------------------------------------------------------------
    # Core forward
    # ------------------------------------------------------------------

    def get_features(self, video: torch.Tensor):
        """
        Args:
            video: (B, C, T, H, W)
        Returns:
            f_p, f_e: (B, d)
            slot_info: dict
        """
        T = video.shape[2]
        frame_p = video[:, :, T // 3, :, :]      # (B, C, H, W)
        frame_e = video[:, :, 2 * T // 3, :, :]  # (B, C, H, W)

        f_p_cls, f_p_patches = self.encode_frame(self.encoder_p, frame_p)
        f_e_cls, f_e_patches = self.encode_frame(self.encoder_e, frame_e)

        f_p, f_e, slot_info = self.apply_slot_attention(
            f_p_cls, f_p_patches, f_e_cls, f_e_patches
        )
        return f_p, f_e, slot_info

    def compute_distances(self, f_p: torch.Tensor, f_e: torch.Tensor) -> torch.Tensor:
        """
        D(T_i · f_p, f_e) for all i.

        Args:
            f_p, f_e: (B, d)
        Returns:
            distances: (B, n)
        """
        f_transformed = torch.einsum('nij,bj->bni', self.T, f_p)   # (B, n, d)
        f_e_exp = f_e.unsqueeze(1).expand_as(f_transformed)         # (B, n, d)
        distances = torch.norm(f_transformed - f_e_exp, p=2, dim=-1)  # (B, n)
        return distances

    def forward(self, video: torch.Tensor):
        """
        Args:
            video: (B, C, T, H, W)
        Returns:
            distances: (B, n)
            f_p:       (B, d)
            f_e:       (B, d)
            slot_info: dict
        """
        f_p, f_e, slot_info = self.get_features(video)
        distances = self.compute_distances(f_p, f_e)
        return distances, f_p, f_e, slot_info


class DualEncoderConcat(nn.Module):
    """
    Two DINO ViT-B/16 encoders for precondition and effect frames.
    f_p and f_e are concatenated and passed through a linear classification head.
    """

    D = 768

    def __init__(self, num_classes: int, dino_ckpt: str,
                 freeze_encoder: bool = False):
        super().__init__()
        self.encoder_p = _load_dino_vit(dino_ckpt)
        self.encoder_e = _load_dino_vit(dino_ckpt)
        self.head = nn.Linear(2 * self.D, num_classes)

        if freeze_encoder:
            for p in list(self.encoder_p.parameters()) + \
                     list(self.encoder_e.parameters()):
                p.requires_grad = False

    def encode_frame(self, encoder: nn.Module, frame: torch.Tensor):
        x = encoder.patch_embed(frame)
        cls_tok = encoder.cls_token.expand(x.shape[0], -1, -1).to(x.dtype)
        x = torch.cat((cls_tok, x), dim=1)
        x = encoder.pos_drop(x + encoder.pos_embed.to(x.dtype))
        x = encoder.blocks(x)
        x = encoder.norm(x)
        return x[:, 0, :]  # CLS token (B, d)

    def forward(self, video: torch.Tensor):
        """
        Args:
            video: (B, C, T, H, W)
        Returns:
            logits: (B, num_classes)
        """
        T = video.shape[2]
        frame_p = video[:, :, T // 3, :, :]
        frame_e = video[:, :, 2 * T // 3, :, :]

        f_p = self.encode_frame(self.encoder_p, frame_p)  # (B, d)
        f_e = self.encode_frame(self.encoder_e, frame_e)  # (B, d)

        logits = self.head(torch.cat([f_p, f_e], dim=1))  # (B, num_classes)
        return logits
