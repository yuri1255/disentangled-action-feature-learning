import torch
import torch.nn as nn
import torch.nn.functional as F


class SlotDinoLoss(nn.Module):
    """
    Total loss for DinoSlotClassifier, following DEVIAS hard_select convention:

      total = cls_loss
            + action_loss          (avg of two frames)
            + scene_loss_weight * scene_loss   (avg of two frames, optional)
            + cosine_loss          (avg of two frames)

    cls_loss:    CE on final classifier  [cat(action_slot_p, action_slot_e) → head]
    action_loss: CE on per-slot action_head for each frame
    scene_loss:  CE on per-slot scene_head for each frame
                 scene targets come from a frozen teacher model (pseudo labels).
                 Skipped when use_scene=False or scene_target is None.
    cosine_loss: push the 2 slots of each frame to be orthogonal (DEVIAS style).
    """

    def __init__(
        self,
        num_action_classes: int,
        num_scene_classes: int,
        scene_loss_weight: float = 1.0,
        use_scene: bool = True,
        scene_criterion: str = 'CE',   # 'CE' or 'KL'
    ):
        super().__init__()
        self.num_action_classes = num_action_classes
        self.num_scene_classes  = num_scene_classes
        self.scene_loss_weight  = scene_loss_weight
        self.use_scene          = use_scene
        self.scene_criterion    = scene_criterion

    # ------------------------------------------------------------------

    @staticmethod
    def _cosine_diversity_loss(slots: torch.Tensor) -> torch.Tensor:
        """
        Penalise cosine similarity between the 2 slots.
        slots: (B, 2, D)
        Following DEVIAS: relu(sim) averaged over off-diagonal pairs.
        """
        normed = F.normalize(slots, p=2, dim=-1)                  # (B, 2, D)
        sim    = torch.bmm(normed, normed.transpose(1, 2))         # (B, 2, 2)
        eye    = torch.eye(2, device=slots.device).unsqueeze(0)    # (1, 2, 2)
        sim    = sim * (1.0 - eye)                                  # zero diagonal
        # num off-diagonal pairs per sample = 2*(2-1) = 2
        return (F.relu(sim).sum(dim=(1, 2)) / 2).mean()

    # ------------------------------------------------------------------

    def forward(
        self,
        logits: torch.Tensor,
        aux: dict,
        target: torch.Tensor,
        scene_target: torch.Tensor = None,
    ):
        """
        Args:
            logits:       (B, num_classes)   — final classifier
            aux:          dict from DinoSlotClassifier.forward()
            target:       (B,) int64         — action labels
            scene_target: (B,) int64 or None — scene labels (pseudo from teacher)
        Returns:
            total_loss:  scalar
            loss_dict:   dict of per-term float values for logging
        """
        device = logits.device
        dtype  = logits.dtype

        # ── Final classification loss ─────────────────────────────────
        cls_loss = F.cross_entropy(logits, target)

        # ── Per-slot scene classification loss (auxiliary, optional) ──
        if self.use_scene and scene_target is not None:
            if self.scene_criterion == 'KL':
                # scene_target is the raw teacher logit (B, num_scene_classes)
                scene_loss = (
                    F.kl_div(
                        F.log_softmax(aux['scene_logit_p'], dim=-1),
                        F.log_softmax(scene_target, dim=-1),
                        reduction='batchmean', log_target=True,
                    ) +
                    F.kl_div(
                        F.log_softmax(aux['scene_logit_e'], dim=-1),
                        F.log_softmax(scene_target, dim=-1),
                        reduction='batchmean', log_target=True,
                    )
                ) / 2.0 * self.scene_loss_weight
            else:  # CE — scene_target is class indices (B,)
                scene_loss = (
                    F.cross_entropy(aux['scene_logit_p'], scene_target) +
                    F.cross_entropy(aux['scene_logit_e'], scene_target)
                ) / 2.0 * self.scene_loss_weight
        else:
            scene_loss = torch.tensor(0.0, device=device, dtype=dtype)

        # ── Cosine diversity loss (following DEVIAS) ──────────────────
        cosine_loss = (
            self._cosine_diversity_loss(aux['slots_p']) +
            self._cosine_diversity_loss(aux['slots_e'])
        ) / 2.0

        # ── Total ─────────────────────────────────────────────────────
        total_loss = cls_loss + scene_loss + cosine_loss

        loss_dict = {
            'cls_loss':    cls_loss.item(),
            'scene_loss':  scene_loss.item() if isinstance(scene_loss, torch.Tensor) else float(scene_loss),
            'cosine_loss': cosine_loss.item(),
        }
        return total_loss, loss_dict
