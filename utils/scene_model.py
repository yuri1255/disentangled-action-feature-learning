"""
Scene teacher model utilities.

Supports two backends:
  1. BirderViTB14 — birder rope_vit_reg4_b14_capi-places365 가중치 직접 로드.
     state dict 키를 birder 포맷에 맞춰 구현하여 별도 birder 설치 불필요.
     RoPE는 learnable 파라미터가 없으므로 생략하고 learned pos_embedding 사용.

  2. TimmViTB16 — 기존 vit_base_patch16_224 timm 모델 (scene_model_ckpt.pth 등).

Usage:
    scene_model = load_scene_model(path, device)
    # scene_model(frame)  →  (B, num_scene_classes)  logits
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# ImageNet → birder normalization wrapper
# ---------------------------------------------------------------------------

class ImageNetToBirderNorm(nn.Module):
    """Video dataloader는 ImageNet stats로 normalize. birder 모델은 다른 stats 기대."""
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD  = [0.229, 0.224, 0.225]
    BIRDER_MEAN   = [0.5248, 0.5372, 0.5086]
    BIRDER_STD    = [0.2135, 0.2103, 0.2622]

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net
        mean_in  = torch.tensor(self.IMAGENET_MEAN).view(1, 3, 1, 1)
        std_in   = torch.tensor(self.IMAGENET_STD).view(1, 3, 1, 1)
        mean_out = torch.tensor(self.BIRDER_MEAN).view(1, 3, 1, 1)
        std_out  = torch.tensor(self.BIRDER_STD).view(1, 3, 1, 1)
        # x_birder = x_imagenet * (std_in/std_out) + (mean_in - mean_out)/std_out
        self.register_buffer('scale', std_in / std_out)
        self.register_buffer('bias',  (mean_in - mean_out) / std_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x * self.scale + self.bias)


# ---------------------------------------------------------------------------
# Transformer building blocks
# ---------------------------------------------------------------------------

class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.scale     = self.head_dim ** -0.5
        self.qkv  = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        H, D = self.num_heads, self.head_dim
        qkv = self.qkv(x).reshape(B, N, 3, H, D).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)                   # (B, H, N, D)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_dim: int, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        # indices 0 and 3 match birder's mlp.0 / mlp.3 keys
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),   # index 0
            nn.GELU(),                 # index 1
            nn.Dropout(0.0),           # index 2
            nn.Linear(mlp_dim, dim),   # index 3
        )
        self.drop_path_prob = drop_path

    def _drop_path(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        if self.drop_path_prob > 0.0 and self.training:
            keep = torch.rand(x.shape[0], 1, 1, device=x.device, dtype=x.dtype)
            keep = (keep >= self.drop_path_prob).float() / (1.0 - self.drop_path_prob)
            return residual + x * keep
        return residual + x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._drop_path(self.attn(self.norm1(x)), x)
        x = self._drop_path(self.mlp(self.norm2(x)), x)
        return x


class _Encoder(nn.Module):
    """encoder.block.N.* 키 구조를 맞추기 위한 wrapper."""
    def __init__(self, blocks: nn.ModuleList):
        super().__init__()
        self.block = blocks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.block:
            x = blk(x)
        return x


# ---------------------------------------------------------------------------
# BirderViTB14: birder rope_vit_reg4_b14 호환 아키텍처
# ---------------------------------------------------------------------------

class BirderViTB14(nn.Module):
    """
    birder rope_vit_reg4_b14_capi-places365 state dict 와 키 이름이 일치하도록 구현.

    State dict 키 매핑:
      class_token                          → self.class_token
      reg_tokens                           → self.reg_tokens
      pos_embedding                        → self.pos_embedding
      conv_proj.{weight,bias}              → self.conv_proj.*
      encoder.block.N.norm1/norm2.*        → self.encoder.block[N].norm1/norm2.*
      encoder.block.N.attn.qkv/proj.*      → self.encoder.block[N].attn.qkv/proj.*
      encoder.block.N.mlp.{0,3}.{weight,bias} → self.encoder.block[N].mlp[0/3].*
      norm.{weight,bias}                   → self.norm.*
      classifier.{weight,bias}             → self.classifier.*

    RoPE는 learnable 파라미터 없음 → 생략. learned pos_embedding으로 대체.
    """

    def __init__(
        self,
        num_classes:    int = 365,
        patch_size:     int = 14,
        hidden_dim:     int = 768,
        num_layers:     int = 12,
        num_heads:      int = 12,
        mlp_dim:        int = 3072,
        num_reg_tokens: int = 4,
        img_size:       int = 224,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        num_patches    = (img_size // patch_size) ** 2          # 16*16 = 256
        num_tokens     = 1 + num_reg_tokens + num_patches       # 261

        self.conv_proj    = nn.Conv2d(3, hidden_dim, kernel_size=patch_size, stride=patch_size)
        self.class_token  = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.reg_tokens   = nn.Parameter(torch.zeros(1, num_reg_tokens, hidden_dim))
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_tokens, hidden_dim))

        # stochastic depth schedule
        dpr = [r.item() for r in torch.linspace(0, drop_path_rate, num_layers)]
        self.encoder = _Encoder(nn.ModuleList([
            TransformerBlock(hidden_dim, num_heads, mlp_dim, drop_path=dpr[i])
            for i in range(num_layers)
        ]))

        self.norm       = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x = self.conv_proj(x).flatten(2).transpose(1, 2)       # (B, 256, D)
        cls = self.class_token.expand(B, -1, -1)
        reg = self.reg_tokens.expand(B, -1, -1)
        x   = torch.cat([cls, reg, x], dim=1)                  # (B, 261, D)
        x   = x + self.pos_embedding
        x   = self.encoder(x)
        x   = self.norm(x)
        return self.classifier(x[:, 0])                        # CLS token → logits


# ---------------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------------

def load_scene_model(path: str, device: torch.device, num_scene_classes: int = 365) -> nn.Module:
    """
    Scene teacher 모델을 로드하여 반환.

    지원 포맷:
      - birder .pt  (rope_vit_reg4_b14_capi-places365.pt)
      - timm   .pth (scene_model_ckpt.pth 등, vit_base_patch16_224 기반)

    반환: eval mode, frozen, device에 올라간 nn.Module
    """
    ckpt = torch.load(path, map_location='cpu')

    if isinstance(ckpt, dict) and 'birder_version' in ckpt:
        # ── birder format ─────────────────────────────────────────────
        cfg   = ckpt.get('config', {})
        state = ckpt['state']

        net = BirderViTB14(
            num_classes    = num_scene_classes,
            patch_size     = 14,
            hidden_dim     = 768,
            num_layers     = 12,
            num_heads      = 12,
            mlp_dim        = 3072,
            num_reg_tokens = 4,
            img_size       = 224,
            drop_path_rate = 0.0,   # inference time: drop path off
        )
        msg = net.load_state_dict(state, strict=True)
        print(f'[load_scene_model] BirderViTB14 loaded from {path}: {msg}')
        model = ImageNetToBirderNorm(net)

    else:
        # ── timm / legacy format ───────────────────────────────────────
        import timm as _timm
        net = _timm.create_model(
            'vit_base_patch16_224', pretrained=False, num_classes=num_scene_classes
        )
        sd  = ckpt.get('model', ckpt)
        msg = net.load_state_dict(sd, strict=False)
        print(f'[load_scene_model] timm ViT-B/16 loaded from {path}: {msg}')
        model = net

    for p in model.parameters():
        p.requires_grad = False
    model.to(device).eval()
    return model
